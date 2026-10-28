from bisect import bisect_left
from collections import deque
import threading

import numpy as np


def _pose_T(p):
    x, y, z, w = p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = [p.position.x, p.position.y, p.position.z]
    return T


class GzWorldPoses:
    def __init__(self, world='erc2025', robot='sirius', probe_prefix='probe_object_',
                 history=4000, rate=None):
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.transport13 import Node, SubscribeOptions
        self._robot, self._prefix = robot, probe_prefix
        self._lock = threading.Lock()
        self._probes = {}
        self._robot_hist = deque(maxlen=history)
        self._node = Node()
        options = SubscribeOptions()
        if rate:
            options.msgs_per_sec = int(rate)
        if not self._node.subscribe(Pose_V, f'/world/{world}/pose/info', self._on_poses,
                                    options):
            raise RuntimeError(f'cannot subscribe to /world/{world}/pose/info')

    def _on_poses(self, msg):
        t = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nsec
        probes, robot = {}, None
        for p in msg.pose:
            if p.name.startswith(self._prefix):
                probes[p.name] = _pose_T(p)
            elif p.name == self._robot:
                robot = _pose_T(p)
        with self._lock:
            self._probes = probes
            if robot is not None:
                self._robot_hist.append((t, robot))

    def probes(self):
        with self._lock:
            return [self._probes[k] for k in sorted(self._probes)]

    def robot_at(self, t_ns, tolerance_ns=50_000_000):
        with self._lock:
            hist = list(self._robot_hist)
        if not hist:
            return None
        ts = [h[0] for h in hist]
        i = min(bisect_left(ts, t_ns), len(ts) - 1)
        k = min((i, max(i - 1, 0)), key=lambda j: abs(ts[j] - t_ns))
        return hist[k][1] if abs(ts[k] - t_ns) <= tolerance_ns else None

    def robot_latest(self):
        with self._lock:
            return self._robot_hist[-1][1] if self._robot_hist else None
