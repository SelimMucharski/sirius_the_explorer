from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import List, Optional

import numpy as np
from probe_search.domain.params import ReportParams
from probe_search.domain.report_rule import (
    DZ_FLAT, in_workspace, workspace_polar, workspace_r_max, workspace_r_min)
from probe_search.domain.visibility import CameraPose, DepthImage


class Status(Enum):
    IDLE = 0
    ACTIVE = 1
    SUCCEEDED = 2
    FAILED = 3


@dataclass(frozen=True)
class SamplePose:
    position: np.ndarray
    axis: np.ndarray
    local_position: Optional[np.ndarray] = None
    local_axis: Optional[np.ndarray] = None
    ground_dz: Optional[float] = None
    ground_z: Optional[float] = None


@dataclass
class Frame:
    stamp: float
    camera: CameraPose
    detections: np.ndarray
    poses: List[SamplePose] = field(default_factory=list)
    depth: Optional[DepthImage] = None
    base_z: Optional[float] = None


@dataclass
class Report:
    index: int
    x: float
    y: float
    z: float
    probability: float
    threshold: float
    robot: tuple
    stamp: float
    sample_pose: Optional[SamplePose] = None
    pregrasp_reached: bool = False
    grasped: bool = False
    grasp_attempts: int = 0


CENTER_TOL = 0.02


@dataclass(frozen=True)
class ReachGoal:
    x: float
    y: float
    params: ReportParams
    direct: bool = False
    stop_early: bool = True
    dz: float = DZ_FLAT
    center: bool = False
    r_target: Optional[float] = None

    def contains(self, q) -> bool:
        if self.r_target is not None:
            r, b = self.polar(q)
            a = self.params.workspace_half_angle_deg - self.params.reach_angle_margin_deg
            return abs(r - self.r_target) <= CENTER_TOL and abs(b) <= math.radians(a)
        ok = bool(in_workspace(q, [self.x], [self.y], self.params, margin=True, dz=self.dz)[0])
        if not ok or not self.center:
            return ok
        return abs(self.polar(q)[0] - self.mid) <= CENTER_TOL

    @property
    def mid(self) -> float:
        if self.r_target is not None:
            return self.r_target
        return 0.5 * (self.r_min + self.r_max)

    @property
    def r_min(self) -> float:
        return float(workspace_r_min(self.params, self.dz))

    @property
    def r_max(self) -> float:
        return float(workspace_r_max(self.params, self.dz))

    def polar(self, q):
        r, b = workspace_polar(q, [self.x], [self.y], self.params)
        return float(r[0]), float(b[0])


class Navigator(ABC):
    @abstractmethod
    def go_to(self, x: float, y: float, yaw: float, precise: bool = False, via=(),
              reach: Optional[ReachGoal] = None):
        pass

    @abstractmethod
    def cancel(self):
        ...

    @abstractmethod
    def back_up(self, distance: float):
        pass

    @abstractmethod
    def retrace(self, points):
        pass

    @abstractmethod
    def rotate(self, angle: float):
        pass

    @abstractmethod
    def status(self) -> Status:
        ...


class Manipulator(ABC):
    @abstractmethod
    def scan(self, x: float, y: float, dz: float):
        pass

    @abstractmethod
    def pregrasp(self, sample: SamplePose):
        pass

    @abstractmethod
    def grasp(self, sample: SamplePose):
        pass

    @abstractmethod
    def stow(self):
        pass

    def reach_hint(self) -> Optional[float]:
        return None

    def pregrasp_unreachable(self) -> bool:
        return False

    def solving(self) -> bool:
        return False

    @abstractmethod
    def status(self) -> Status:
        ...


class Reporter(ABC):
    @abstractmethod
    def report(self, report: Report):
        ...
