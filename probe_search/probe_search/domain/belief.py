from dataclasses import dataclass
import math

import numpy as np
from probe_search.domain.detector_model import DetectorModel
from probe_search.domain.params import BeliefParams
from probe_search.domain.terrain import Grid
from probe_search.domain.visibility import N_SUB, VisibleSet


Q_MIN = 1e-6
SEEN_PD = 0.5


def bin_entropy(p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def logit(p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return np.log(p / (1.0 - p))


def presence(p) -> float:
    return float(-np.expm1(np.log1p(-np.clip(np.asarray(p, float), 0.0, 1.0 - 1e-15)).sum()))


@dataclass
class UpdateResult:
    n_updated: int
    n_gated: int
    n_detections: int
    max_ell_gain: float


class Belief:
    def __init__(self, grid: Grid, prior: np.ndarray, params: BeliefParams,
                 model: DetectorModel):
        if prior.shape != (grid.size,):
            raise ValueError(f'prior {prior.shape} != ({grid.size},)')
        self.grid = grid
        self.params = params
        self.model = model
        self.active = prior > 0
        self.p0 = np.asarray(prior, float).copy()
        self.ell = np.where(self.active, np.clip(logit(prior), params.ell_min, params.ell_max),
                            -np.inf)
        self.cx, self.cy = grid.centers()
        n_dir = params.gate_dir_buckets
        if not 1 <= n_dir <= 64:
            raise ValueError('gate_dir_buckets musi być w [1, 64]')
        self._n_range = 64 // n_dir
        self._gate = np.zeros(grid.size, np.uint64)
        self.q = np.ones((grid.size, N_SUB), np.float32)
        self.sub_w = None
        self.sub_seen = np.zeros((grid.size, N_SUB), bool)

    @staticmethod
    def uniform_prior(active: np.ndarray, n_samples: int, weights=None) -> np.ndarray:
        w = active.astype(float) if weights is None else np.clip(weights, 0, None) * active
        total = w.sum()
        if total <= 0:
            raise ValueError('brak komórek dostępnych dla próbek')
        return np.clip(n_samples * w / total, 0.0, 0.5)

    @property
    def p(self) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.ell))

    def set_p(self, ids, p):
        self.ell[ids] = logit(p)

    def mass(self) -> float:
        return float(self.p[self.active].sum())

    def coverage(self, detected: float = 0.5) -> float:
        base = self.p0 > 0
        if not base.any():
            return 0.0
        covered = ~self.active | (self.p <= (1.0 - detected) * self.p0)
        return float((covered & base).sum() / base.sum())

    def mass_split(self):
        p = np.where(self.active, self.p, 0.0)
        observed = self._gate != 0
        unseen = float(p[~observed].sum())
        ids = np.flatnonzero(observed & self.active & self.sub_seen.any(axis=1))
        w = self.sub_w if self.sub_w is not None else np.full(N_SUB, 1.0 / N_SUB)
        wq = w[None, :] * self.q[ids]
        share = (wq * ~self.sub_seen[ids]).sum(axis=1) / np.maximum(wq.sum(axis=1), 1e-12)
        hidden = float((p[ids] * share).sum())
        return unseen, hidden, float(p.sum()) - unseen - hidden

    def entropy(self) -> float:
        return float(bin_entropy(self.p[self.active]).sum())

    def copy(self) -> 'Belief':
        b = Belief.__new__(Belief)
        b.__dict__.update(self.__dict__)
        b.ell = self.ell.copy()
        b.active = self.active.copy()
        b._gate = self._gate.copy()
        b.q = self.q.copy()
        b.sub_seen = self.sub_seen.copy()
        return b

    def _gate_bits(self, ids, cam_xy, r):
        b = np.arctan2(np.asarray(cam_xy[1]) - self.cy[ids], np.asarray(cam_xy[0]) - self.cx[ids])
        n_dir = self.params.gate_dir_buckets
        d = np.floor((b + math.pi) / (2 * math.pi) * n_dir + 0.5).astype(np.int64) % n_dir
        r0 = self.params.gate_range_min
        rb = np.floor(np.log(np.maximum(r, r0) / r0) / math.log(self.params.gate_range_ratio))
        rb = np.clip(rb.astype(np.int64), 0, self._n_range - 1)
        return np.left_shift(np.uint64(1), (d * self._n_range + rb).astype(np.uint64))

    def update(self, vis: VisibleSet, detections_xy: np.ndarray, cam_xy,
               use_gate: bool = True, model: DetectorModel = None) -> UpdateResult:
        model = model or self.model
        det = np.asarray(detections_xy, float).reshape(-1, 2)
        keep = self.active[vis.ids]
        ids, r, alpha = vis.ids[keep], vis.r[keep], vis.alpha[keep]
        if len(ids) == 0:
            return UpdateResult(0, 0, len(det), 0.0)
        pd_full = model.pd(r, alpha)
        pd = pd_full
        sub = None
        if vis.sub is not None:
            sub = vis.sub[keep]
            self.sub_w = vis.sub_w
            wq = vis.sub_w[None, :] * self.q[ids]
            pd = pd_full * (wq * sub).sum(axis=1) / np.maximum(wq.sum(axis=1), 1e-12)
        elif vis.frac is not None:
            pd = pd_full * vis.frac[keep]
        dens = None
        if len(det):
            dens = self._densities(ids, r, det, model)
            pd = np.where((dens > 0).any(axis=1), pd_full, pd)
            if self.params.explain_away:
                own = pd[:, None] * dens * self.p[ids, None]
                other = np.maximum(own.sum(axis=0)[None, :] - own, 0.0)
            else:
                other = np.zeros_like(dens)
        novel = np.ones(len(ids), bool)
        bits = None
        if use_gate:
            bits = self._gate_bits(ids, cam_xy, r)
            novel = (self._gate[ids] & bits) == 0
        n_gated = int((~novel).sum())
        ids, pd, pd_full = ids[novel], pd[novel], pd_full[novel]
        if len(ids) == 0:
            return UpdateResult(0, n_gated, len(det), 0.0)
        if sub is not None:
            sub = sub[novel]
            quiet = np.ones(len(ids), bool) if dens is None else ~(dens[novel] > 0).any(axis=1)
            k = ids[quiet]
            self.q[k] = np.maximum(self.q[k] * (1.0 - pd_full[quiet, None] * sub[quiet]),
                                   Q_MIN)
            self.sub_seen[ids] |= (sub > 0.5) & (pd_full[:, None] >= SEEN_PD)

        lr = 1.0 - pd
        if dens is not None:
            lr = lr + pd * (dens[novel] / (model.lambda_fa + other[novel])).sum(axis=1)
        gain = np.log(np.maximum(lr, 1e-300))
        self.ell[ids] = np.clip(self.ell[ids] + gain, self.params.ell_min, self.params.ell_max)
        if use_gate:
            np.bitwise_or.at(self._gate, ids, bits[novel])
        return UpdateResult(len(ids), n_gated, len(det), float(gain.max()))

    def _densities(self, ids, r, det, model) -> np.ndarray:
        sigma = model.sigma(r)
        d2 = ((self.cx[ids, None] - det[None, :, 0]) ** 2
              + (self.cy[ids, None] - det[None, :, 1]) ** 2)
        s2 = (sigma ** 2 + self.grid.res ** 2 / 12.0)[:, None]
        dens = np.exp(-d2 / (2 * s2)) / (2 * math.pi * s2)
        w = self.params.detection_window_sigmas
        return np.where(d2 <= (w * w) * s2, dens, 0.0)

    def clear(self, x: float, y: float, radius: float):
        m = self.active & ((self.cx - x) ** 2 + (self.cy - y) ** 2 <= radius * radius)
        self.ell[m] = -np.inf
        self.active[m] = False
        self.q[m] = 1.0
        self.sub_seen[m] = False

    def reset_to_prior(self, ids, prior: np.ndarray):
        ids = ids[self.active[ids]]
        self.ell[ids] = np.clip(logit(prior[ids]), self.params.ell_min, self.params.ell_max)
        self.q[ids] = 1.0
        self.sub_seen[ids] = False

    def view_novelty(self, views) -> np.ndarray:
        key = (self.params.gate_dir_buckets, self.params.gate_range_ratio,
               self.params.gate_range_min)
        if getattr(views, '_gate_key', None) != key:
            rows = np.repeat(np.arange(len(views)), np.diff(views.indptr))
            views._gate_bits = self._gate_bits(views.indices, (views.cam_x[rows],
                                                               views.cam_y[rows]), views.r)
            views._gate_key = key
        return (self._gate[views.indices] & views._gate_bits) == 0

    def observed(self) -> np.ndarray:
        return self._gate != 0

    def view_counts(self) -> np.ndarray:
        return _POPCOUNT8[self._gate.view(np.uint8)].reshape(-1, 8).sum(axis=1)


_POPCOUNT8 = np.array([bin(i).count('1') for i in range(256)], np.uint8)


def no_detection_update(p: np.ndarray, pd: np.ndarray) -> np.ndarray:
    return p * (1.0 - pd) / (1.0 - p * pd)
