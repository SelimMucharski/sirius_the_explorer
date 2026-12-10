import math
from typing import Optional

import numpy as np
from probe_search.domain.params import SearchParams
from probe_search.domain.strategies.base import (
    Action, OBSERVE, PlanningContext, Strategy, threshold_approach)
from probe_search.domain.travel import TravelModel


def lane_spacing(params: SearchParams) -> float:
    pl = params.planner
    return (2 * params.detector.r_full * math.sin(params.hfov / 2)
            * (1.0 - pl.meander_overlap))


def _lane_points(travel: TravelModel, params: SearchParams, shift: float):
    trav = travel.traversable
    xs, ys = travel.cx[trav], travel.cy[trav]
    along_x = (xs.max() - xs.min()) >= (ys.max() - ys.min())
    a, b = (xs, ys) if along_x else (ys, xs)
    spacing = lane_spacing(params)
    step = params.planner.meander_waypoint_step
    pts = np.arange(a.min(), a.max() + step, step)
    lanes = []
    for lb in np.arange(b.min() + spacing / 2 + shift, b.max(), spacing):
        px, py = (pts, np.full_like(pts, lb)) if along_x else (np.full_like(pts, lb), pts)
        c = travel.grid.flat_index(px, py)
        good = c >= 0
        good[good] = (travel.traversable[c[good]]
                      & (travel.clearance[c[good]] >= params.views.edge_clearance))
        lanes.append(np.c_[px[good], py[good]])
    yaw0 = 0.0 if along_x else math.pi / 2
    return lanes, yaw0


def _ordered(lanes, yaw0, start):
    k, up, flip, flip2 = start
    k = min(k, len(lanes) - 1)
    idx = list(range(len(lanes)))
    first = idx[k:] if up else idx[:k + 1][::-1]
    second = idx[:k][::-1] if up else idx[k + 1:]
    out = []
    for order, backward in ((first, flip), (second, flip2)):
        for i in order:
            p = lanes[i][::-1] if backward else lanes[i]
            yaw = yaw0 + (math.pi if backward else 0.0)
            out += [(x, y, yaw) for x, y in p]
            if len(p):
                backward = not backward
    return np.array(out) if out else np.empty((0, 3))


def build_waypoints(travel: TravelModel, params: SearchParams, shift: float = 0.0,
                    start=(0, True, False, False)):
    arr = _ordered(*_lane_points(travel, params, shift), start)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def nearest_start(travel: TravelModel, params: SearchParams, drive: np.ndarray):
    lanes, yaw0 = _lane_points(travel, params, 0.0)
    pts = np.concatenate([ln for ln in lanes if len(ln)]) if lanes else np.empty((0, 2))
    cells = travel.grid.flat_index(pts[:, 0], pts[:, 1])
    ok = (cells >= 0) & np.isfinite(drive[np.maximum(cells, 0)])
    cid = {}
    for c in cells[ok]:
        cid.setdefault(int(c), len(cid))
    keys = np.array(list(cid), int)
    T = np.array([travel.drive_times(travel.cx[c], travel.cy[c])[keys] for c in keys])
    best, best_t = (0, True, False, False), np.inf
    for k in range(len(lanes)):
        for up in (True, False):
            for flip in (False, True):
                for flip2 in (False, True):
                    arr = _ordered(lanes, yaw0, (k, up, flip, flip2))
                    c = travel.grid.flat_index(arr[:, 0], arr[:, 1])
                    r = [cid[int(x)] for x in c if int(x) in cid]
                    if not r:
                        continue
                    t = drive[keys[r[0]]] + T[r[:-1], r[1:]].sum()
                    if t < best_t:
                        best, best_t = (k, up, flip, flip2), t
    return best


class Meander(Strategy):
    name = 'meander'

    def __init__(self, params: SearchParams):
        super().__init__(params)
        self.wp = None
        self.next = 0
        self.coverage_pass = 1
        self.variant = (0, True, False, False)

    def _skip_reached(self, ctx: PlanningContext):
        xs, ys, _ = self.wp
        r = self.params.planner.waypoint_reached
        while self.next < len(xs):
            c = int(ctx.travel.grid.flat_index(xs[self.next], ys[self.next]))
            near = math.hypot(xs[self.next] - ctx.q[0], ys[self.next] - ctx.q[1]) <= r
            if near or c < 0 or not np.isfinite(ctx.drive[c]):
                self.next += 1
            else:
                break

    def choose(self, ctx: PlanningContext) -> Optional[Action]:
        a = threshold_approach(ctx, self.params.planner.approach_threshold)
        if a is not None:
            return a
        if self.wp is None:
            self.variant = nearest_start(ctx.travel, self.params, ctx.drive)
            self.wp = build_waypoints(ctx.travel, self.params, 0.0, self.variant)
        self._skip_reached(ctx)
        passes = self.params.planner.coverage_passes
        while self.next >= len(self.wp[0]):
            if passes > 0 and self.coverage_pass >= passes:
                return None
            self.coverage_pass += 1
            even = self.coverage_pass % 2 == 0
            xs, ys, yaws = build_waypoints(
                ctx.travel, self.params, lane_spacing(self.params) / 2 if even else 0.0,
                self.variant)
            if len(xs) == 0:
                return None
            if even:
                xs, ys, yaws = xs[::-1], ys[::-1], np.mod(yaws[::-1] + math.pi, 2 * math.pi)
            self.wp, self.next = (xs, ys, yaws), 0
            self._skip_reached(ctx)
        xs, ys, yaws = self.wp
        i = self.next
        c = int(ctx.travel.grid.flat_index(xs[i], ys[i]))
        T = ctx.travel.pose_times(ctx.q, [xs[i]], [ys[i]], [yaws[i]], ctx.drive, [c])[0]
        return Action(OBSERVE, float(xs[i]), float(ys[i]), float(yaws[i]), 1.0, float(T),
                      detail=f'meander przejście {self.coverage_pass} punkt {i + 1}/{len(xs)}')

    def on_reached(self, action: Action):
        if action.kind == OBSERVE and self.wp is not None:
            self.next += 1

    def on_failed(self, action: Action):
        self.on_reached(action)
