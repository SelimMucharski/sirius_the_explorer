from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from ig_search.domain.params import ReportParams
from ig_search.domain.report_rule import DZ_FLAT, in_workspace, workspace_polar, workspace_r_max
from ig_search.domain.visibility import CameraPose
import numpy as np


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


@dataclass
class Frame:
    stamp: float
    camera: CameraPose
    detections: np.ndarray
    poses: List[SamplePose] = field(default_factory=list)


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


@dataclass(frozen=True)
class ReachGoal:
    x: float
    y: float
    params: ReportParams
    direct: bool = False
    stop_early: bool = True
    dz: float = DZ_FLAT

    def contains(self, q) -> bool:
        return bool(in_workspace(q, [self.x], [self.y], self.params, margin=True,
                                 dz=self.dz)[0])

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

    @abstractmethod
    def status(self) -> Status:
        ...


class Reporter(ABC):
    @abstractmethod
    def report(self, report: Report):
        ...
