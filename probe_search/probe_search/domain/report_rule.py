from dataclasses import dataclass
import math

import numpy as np
from probe_search.domain.belief import Belief, presence
from probe_search.domain.params import ReportParams


def workspace_polar(q, xs, ys, params: ReportParams):
    x, y, psi = q
    rx = x + params.workspace_root_x * math.cos(psi)
    ry = y + params.workspace_root_x * math.sin(psi)
    dx, dy = np.asarray(xs, float) - rx, np.asarray(ys, float) - ry
    bearing = (np.arctan2(dy, dx) - psi + math.pi) % (2 * math.pi) - math.pi
    return np.hypot(dx, dy), bearing


DZ_FLAT = 0.015


def workspace_r_max(params: ReportParams, dz=DZ_FLAT):
    dzs = np.asarray(params.workspace_dz, float)
    rs = np.asarray(params.workspace_r_max_dz, float)
    dz = np.asarray(dz, float)
    slope = (rs[1] - rs[0]) / (dzs[1] - dzs[0])
    return np.where(dz < dzs[0], rs[0] + slope * (dz - dzs[0]), np.interp(dz, dzs, rs))


R_MIN_LYING = 0.60
R_MIN_BAND = 0.02


def workspace_r_min(params: ReportParams, dz=DZ_FLAT):
    lo = np.minimum(params.workspace_r_min, workspace_r_max(params, dz) - R_MIN_BAND)
    return np.maximum(lo, min(R_MIN_LYING, params.workspace_r_min))


def reach_ring_width(params: ReportParams, dz=DZ_FLAT):
    return (workspace_r_max(params, dz) - params.reach_margin
            - (workspace_r_min(params, dz) + params.reach_margin))


def in_workspace(q, xs, ys, params: ReportParams, margin: bool = False,
                 dz=DZ_FLAT) -> np.ndarray:
    r, bearing = workspace_polar(q, xs, ys, params)
    m = params.reach_margin if margin else 0.0
    a = params.workspace_half_angle_deg - (params.reach_angle_margin_deg if margin else 0.0)
    return ((r >= workspace_r_min(params, dz) + m) & (r <= workspace_r_max(params, dz) - m)
            & (np.abs(bearing) <= math.radians(a)))


def threshold(n_reported: int, params: ReportParams) -> float:
    t = params.thresholds
    return t[min(n_reported, len(t) - 1)]


@dataclass(frozen=True)
class ReportCheck:
    x: float
    y: float
    probability: float
    in_reach: bool


def check_report(belief: Belief, q, x0: float, y0: float, params: ReportParams,
                 search_radius: float = 0.5, dz=DZ_FLAT) -> ReportCheck:
    p = belief.p
    near = belief.active & (np.hypot(belief.cx - x0, belief.cy - y0) <= search_radius)
    if not near.any() or p[near].max() <= 0:
        return ReportCheck(x0, y0, 0.0, bool(in_workspace(q, [x0], [y0], params, dz=dz)[0]))
    ids = np.flatnonzero(near)
    peak = ids[np.argmax(p[ids])]
    local = ids[np.hypot(belief.cx[ids] - belief.cx[peak], belief.cy[ids] - belief.cy[peak])
                <= params.epsilon + belief.grid.res / 2]
    w = p[local]
    x = float((w * belief.cx[local]).sum() / w.sum())
    y = float((w * belief.cy[local]).sum() / w.sum())
    ball = ids[np.hypot(belief.cx[ids] - x, belief.cy[ids] - y)
               <= params.epsilon + belief.grid.res / 2]
    prob = presence(p[ball])
    return ReportCheck(x, y, prob, bool(in_workspace(q, [x], [y], params, dz=dz)[0]))
