from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from probe_search.domain.belief import Belief
from probe_search.domain.candidates import Candidate
from probe_search.domain.params import SearchParams
from probe_search.domain.travel import TravelModel
from probe_search.domain.views import ViewSet

OBSERVE = 'observe'
APPROACH = 'approach'


@dataclass
class Action:
    kind: str
    x: float
    y: float
    yaw: float
    value: float
    time: float
    view: int = -1
    candidate: Optional[Candidate] = None
    detail: str = ''
    plan: tuple = ()


@dataclass
class PlanningContext:
    q: tuple
    belief: Belief
    views: ViewSet
    travel: TravelModel
    drive: np.ndarray
    candidates: List[Candidate]
    params: SearchParams
    elapsed: float = 0.0
    n_reported: int = 0
    blocked_candidates: List[tuple] = field(default_factory=list)
    view_blocked: np.ndarray = None
    raw_candidates: List[Candidate] = field(default_factory=list)

    def view_times(self) -> np.ndarray:
        v = self.views
        T = self.travel.pose_times(self.q, v.xs, v.ys, v.yaws, self.drive, v.cells)
        T[~v.ok | ~np.isfinite(T)] = np.inf
        if self.view_blocked is not None:
            T[self.view_blocked] = np.inf
        return T

    def approach_time(self, cand: Candidate):
        if len(cand.app_cell) == 0:
            return -1, np.inf
        T = self.travel.pose_times(self.q, cand.app_x, cand.app_y, cand.app_yaw, self.drive,
                                   cand.app_cell)
        k = int(np.argmin(T))
        return k, float(T[k])

    def approach_action(self, cand: Candidate, value: float) -> Optional[Action]:
        k, T = self.approach_time(cand)
        if k < 0 or not np.isfinite(T):
            return None
        return Action(APPROACH, float(cand.app_x[k]), float(cand.app_y[k]),
                      float(cand.app_yaw[k]), value, T, candidate=cand,
                      detail=f'dojazd do ŝ=({cand.x:.2f}, {cand.y:.2f}) P_k={cand.mass:.2f}')

    def observe_action(self, v: int, value: float, T: float, detail: str = '') -> Action:
        vs = self.views
        return Action(OBSERVE, float(vs.xs[v]), float(vs.ys[v]), float(vs.yaws[v]), value,
                      float(T), view=v, detail=detail)


class Strategy(ABC):
    name = 'base'
    uses_raw_detections = False

    def __init__(self, params: SearchParams):
        self.params = params

    @abstractmethod
    def choose(self, ctx: PlanningContext) -> Optional[Action]:
        pass

    def value_of(self, ctx: PlanningContext, action: Action) -> float:
        return action.value

    def on_reached(self, action: Action):
        pass

    def on_failed(self, action: Action):
        pass


def threshold_approach(ctx: PlanningContext, threshold: float) -> Optional[Action]:
    best = None
    for c in ctx.candidates:
        if c.mass < threshold:
            continue
        a = ctx.approach_action(c, value=np.inf)
        if a is not None and (best is None or a.time < best.time):
            best = a
    return best
