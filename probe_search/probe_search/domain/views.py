from dataclasses import asdict
import hashlib
import json
import math
import os
import time

import numpy as np
from probe_search.domain.detector_model import DetectorModel
from probe_search.domain.params import CameraParams, ViewParams
from probe_search.domain.travel import TravelModel
from probe_search.domain.visibility import Visibility
from scipy.sparse import csr_matrix

CACHE_VERSION = 'views-v2'


class ViewSet:
    def __init__(self, xs, ys, yaws, cells, indptr, indices, r, alpha, n_cells,
                 build_time: float = 0.0, cam_x=None, cam_y=None):
        self.xs, self.ys, self.yaws = xs, ys, yaws
        self.cam_x, self.cam_y = cam_x, cam_y
        self.cells = cells
        self.indptr, self.indices = indptr, indices
        self.r, self.alpha = r, alpha
        self.n_cells = n_cells
        self.ok = np.ones(len(xs), bool)
        self.build_time = build_time
        self.V = self.RV = None
        self.frac = None

    def __len__(self):
        return len(self.xs)

    def apply_model(self, model: DetectorModel):
        pd = model.pd(self.r, self.alpha).astype(np.float32)
        if self.frac is not None:
            pd = pd * self.frac.astype(np.float32)
        shape = (len(self.xs), self.n_cells)
        self.V = csr_matrix((pd, self.indices, self.indptr), shape=shape)
        self.RV = csr_matrix((pd * self.r, self.indices, self.indptr), shape=shape)

    def near(self, xs, ys, radius: float) -> np.ndarray:
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        if len(xs) == 0:
            return np.empty(0, np.int64)
        cx = self.cam_x if self.cam_x is not None else self.xs
        cy = self.cam_y if self.cam_y is not None else self.ys
        dx = np.maximum(np.maximum(xs.min() - cx, cx - xs.max()), 0.0)
        dy = np.maximum(np.maximum(ys.min() - cy, cy - ys.max()), 0.0)
        cand = np.flatnonzero(dx * dx + dy * dy <= radius * radius)
        if len(cand) == 0:
            return cand
        out = np.zeros(len(cand), bool)
        for i in range(0, len(xs), 512):
            d2 = ((cx[cand, None] - xs[None, i:i + 512]) ** 2
                  + (cy[cand, None] - ys[None, i:i + 512]) ** 2)
            out |= (d2 <= radius * radius).any(axis=1)
        return cand[out]

    def occlude(self, vis: Visibility, rows, occ_xy: np.ndarray, model: DetectorModel,
                margin: float = 0.4) -> int:
        rows = np.unique(np.asarray(rows, np.int64))
        occ_xy = np.asarray(occ_xy, float).reshape(-1, 2)
        if len(rows) == 0 or len(occ_xy) == 0:
            return 0
        cx = self.cam_x if self.cam_x is not None else self.xs
        cy = self.cam_y if self.cam_y is not None else self.ys
        frac = np.ones(len(self.indices)) if self.frac is None else self.frac.astype(float)
        changed = np.zeros(len(self.indices), bool)
        for v in rows:
            s, e = self.indptr[v], self.indptr[v + 1]
            if s == e:
                continue
            ids = self.indices[s:e]
            ox, oy = occ_xy[:, 0] - cx[v], occ_xy[:, 1] - cy[v]
            od = np.hypot(ox, oy)
            ob = np.arctan2(oy, ox)
            off = np.abs((ob - self.yaws[v] + np.pi) % (2 * np.pi) - np.pi)
            near = (od <= vis.cam.r_max) & (
                off <= vis.hfov / 2 + np.arctan2(margin, np.maximum(od, 1e-3)))
            if not near.any():
                continue
            od, ob = od[near], ob[near]
            px, py = vis.cx[ids] - cx[v], vis.cy[ids] - cy[v]
            pd = np.hypot(px, py)
            far = np.flatnonzero(pd > od.min() - margin)
            if len(far) == 0:
                continue
            px, py, pd = px[far], py[far], pd[far]
            dbear = np.abs((np.arctan2(py, px)[:, None] - ob[None, :] + np.pi)
                           % (2 * np.pi) - np.pi)
            shadow = ((pd[:, None] > od[None, :] - margin)
                      & (dbear <= np.arctan2(margin, np.maximum(od, 1e-3))[None, :] + 1e-9))
            cand = far[shadow.any(axis=1)]
            if len(cand) == 0:
                continue
            pose = vis.camera_pose(self.xs[v], self.ys[v], self.yaws[v])
            f = vis.clear_of_obstacles(pose, ids[cand], self.r[s:e][cand].astype(float))
            k = s + cand
            lower = f < frac[k] - 1e-6
            frac[k[lower]] = f[lower]
            changed[k[lower]] = True
        n = int(changed.sum())
        if n:
            keep = frac > 0
            c = np.concatenate([[0], np.cumsum(keep)])
            self.indptr = c[self.indptr].astype(np.int64)
            self.indices, self.r, self.alpha = (self.indices[keep], self.r[keep],
                                                self.alpha[keep])
            self.frac = frac[keep].astype(np.float32)
            self._gate_key = None
            self.apply_model(model)
        return n

    @staticmethod
    def build(vis: Visibility, travel: TravelModel, params: ViewParams,
              cache_dir: str = '') -> 'ViewSet':
        key = _cache_key(vis, travel, params)
        path = os.path.join(cache_dir, f'views_{key}.npz') if cache_dir else ''
        if path and os.path.exists(path):
            return ViewSet._load(path)
        t0 = time.monotonic()
        g = travel.grid
        s = max(1, int(round(params.vp_step / g.res)))
        sel = np.zeros(g.shape, bool)
        sel[s // 2::s, s // 2::s] = True
        cells = np.flatnonzero(sel.ravel() & travel.traversable
                               & (travel.clearance >= params.edge_clearance))
        yaws = np.arange(params.n_yaw) * 2.0 * math.pi / params.n_yaw
        xs, ys, ws, cs, kx, ky = [], [], [], [], [], []
        indptr, idx, rr, aa = [0], [], [], []
        for c in cells:
            for yaw in yaws:
                pose = vis.camera_pose(travel.cx[c], travel.cy[c], yaw)
                v = vis.visible(pose)
                if len(v) == 0:
                    continue
                kx.append(pose.position[0])
                ky.append(pose.position[1])
                xs.append(travel.cx[c])
                ys.append(travel.cy[c])
                ws.append(yaw)
                cs.append(c)
                order = np.argsort(v.ids)
                idx.append(v.ids[order])
                rr.append(v.r[order])
                aa.append(v.alpha[order])
                indptr.append(indptr[-1] + len(v))
        if not xs:
            raise RuntimeError('brak póz obserwacji - sprawdź mapę, vp_step i przejezdność')
        vs = ViewSet(np.array(xs), np.array(ys), np.array(ws), np.array(cs, np.int64),
                     np.array(indptr, np.int64), np.concatenate(idx).astype(np.int32),
                     np.concatenate(rr).astype(np.float32),
                     np.concatenate(aa).astype(np.float32), g.size, time.monotonic() - t0,
                     np.array(kx), np.array(ky))
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez_compressed(path, xs=vs.xs, ys=vs.ys, yaws=vs.yaws, cells=vs.cells,
                                indptr=vs.indptr, indices=vs.indices, r=vs.r, alpha=vs.alpha,
                                n_cells=g.size, build_time=vs.build_time, cam_x=vs.cam_x,
                                cam_y=vs.cam_y)
        return vs

    @staticmethod
    def _load(path: str) -> 'ViewSet':
        d = np.load(path)
        return ViewSet(d['xs'], d['ys'], d['yaws'], d['cells'], d['indptr'], d['indices'],
                       d['r'], d['alpha'], int(d['n_cells']), float(d['build_time']),
                       d['cam_x'], d['cam_y'])


def _cache_key(vis: Visibility, travel: TravelModel, params: ViewParams) -> str:
    h = hashlib.sha1(CACHE_VERSION.encode())
    h.update(np.ascontiguousarray(vis.hm.h).tobytes())
    h.update(np.ascontiguousarray(travel.traversable).tobytes())
    h.update(json.dumps([asdict(vis.cam) if isinstance(vis.cam, CameraParams) else str(vis.cam),
                         vis.hfov, vis.vfov, asdict(params), asdict(travel.p),
                         vars(travel.grid), vars(vis.hm.grid)], sort_keys=True,
                        default=str).encode())
    return h.hexdigest()[:16]
