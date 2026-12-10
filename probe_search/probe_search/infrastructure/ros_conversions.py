import math

import numpy as np
from probe_search.application.ports import SamplePose
from probe_search.domain.visibility import CameraPose

OPTICAL_TO_BODY = np.array([[0.0, -1.0, 0.0],
                            [0.0, 0.0, -1.0],
                            [1.0, 0.0, 0.0]])


def quat_to_R(x, y, z, w) -> np.ndarray:
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_to_quat(yaw: float):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def transform_to_T(tf) -> np.ndarray:
    r, t = tf.transform.rotation, tf.transform.translation
    T = np.eye(4)
    T[:3, :3] = quat_to_R(r.x, r.y, r.z, r.w)
    T[:3, 3] = [t.x, t.y, t.z]
    return T


def T_to_q(T: np.ndarray) -> tuple:
    return float(T[0, 3]), float(T[1, 3]), float(math.atan2(T[1, 0], T[0, 0]))


def optical_camera_pose(T_map_optical: np.ndarray) -> CameraPose:
    return CameraPose(T_map_optical[:3, 3].copy(), T_map_optical[:3, :3] @ OPTICAL_TO_BODY)


def detection_to_sample(pose) -> SamplePose:
    p, o = pose.position, pose.orientation
    R = quat_to_R(o.x, o.y, o.z, o.w)
    return SamplePose(np.array([p.x, p.y, p.z]), R[:, 2].copy())
