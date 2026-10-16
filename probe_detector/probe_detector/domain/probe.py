from dataclasses import dataclass
from typing import Tuple

import numpy as np

KEYPOINT_AXIS_Z = np.array([-0.200, -0.160, -0.050, 0.0])
PROBE_LENGTH = 0.200
PROBE_DIAMETER = 0.030


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_k(cls, k, width: int, height: int) -> 'CameraIntrinsics':
        k = np.asarray(k, float).reshape(3, 3)
        return cls(k[0, 0], k[1, 1], k[0, 2], k[1, 2], int(width), int(height))

    def backproject(self, uv: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.stack([(uv[:, 0] - self.cx) * z / self.fx,
                         (uv[:, 1] - self.cy) * z / self.fy, z], 1)

    def project(self, p: np.ndarray) -> np.ndarray:
        return np.stack([self.fx * p[:, 0] / p[:, 2] + self.cx,
                         self.fy * p[:, 1] / p[:, 2] + self.cy], 1)


@dataclass(frozen=True)
class ProbeKeypoints:
    keypoints: np.ndarray
    box_xyxy: Tuple[float, float, float, float]
    score: float


@dataclass(frozen=True)
class ProbePose:
    centre: np.ndarray
    face: np.ndarray
    axis: np.ndarray
    spread: float
    score: float

    def quaternion(self) -> Tuple[float, float, float, float]:
        z = np.array([0.0, 0.0, 1.0])
        a = self.axis / np.linalg.norm(self.axis)
        c = float(z @ a)
        if c < -1 + 1e-9:
            return (1.0, 0.0, 0.0, 0.0)
        v = np.cross(z, a)
        w = 1.0 + c
        q = np.array([v[0], v[1], v[2], w])
        q /= np.linalg.norm(q)
        return tuple(float(x) for x in q)
