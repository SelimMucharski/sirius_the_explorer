import csv
import json
import math
import os
import time

from geometry_msgs.msg import PoseArray
import numpy as np
from probe_detector.infrastructure.gz_world_poses import GzWorldPoses
from probe_search_interfaces.msg import MissionStatus, SampleReport
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
import tf2_ros


def _quat_R(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


DONE, TIMEOUT = MissionStatus.DONE, MissionStatus.TIMEOUT
STATE_NAMES = {DONE: 'DONE', TIMEOUT: 'TIMEOUT', MissionStatus.IMMOBILIZED: 'IMMOBILIZED'}


class ProbeWatch(Node):
    def __init__(self):
        super().__init__('probe_watch')
        self.declare_parameter('output', '/tmp/probe_watch')
        self.declare_parameter('moved_threshold', 0.02)
        self.declare_parameter('seed', -1)
        self.declare_parameter('variant', '')
        self.declare_parameter('tip_angle', 60.0)
        self.declare_parameter('tip_time', 3.0)
        self.declare_parameter('world', 'erc2025')
        self.out = self.get_parameter('output').value
        self.moved_threshold = self.get_parameter('moved_threshold').value
        os.makedirs(self.out, exist_ok=True)
        self.gt = GzWorldPoses(self.get_parameter('world').value, 'sirius', 'probe_object_',
                               rate=10)
        self.ref = None
        self.ref_upright = {}
        self.last = {}
        self.rows = []
        self.moved = {}
        self.max_shift = {}
        self.removed = {}
        self.reports = []
        self.robot_rows = []
        self.status_rows = []
        self.strategy = ''
        self.distance = 0.0
        self.elapsed = 0.0
        self.wall0 = None
        self.done = False
        self.tilted_since = None
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(MissionStatus, '/probe_search/status', self.on_status, 10)
        self.create_subscription(SampleReport, '/probe_search/report', self.on_report, reliable)
        self.create_timer(0.5, self.sample)
        self.declare_parameter('camera_frame', 'front_rgb_camera_optical')
        self.declare_parameter('view_range', 4.0)
        self.declare_parameter('match_radius', 0.3)
        self.tf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf, self)
        self.cam_info, self.depth = None, None
        self.events = {}
        self.create_subscription(CameraInfo, '/front/color/camera_info',
                                 lambda m: setattr(self, 'cam_info', m), qos_profile_sensor_data)
        self.create_subscription(Image, '/front/depth/image_raw',
                                 lambda m: setattr(self, 'depth', m), qos_profile_sensor_data)
        self.create_subscription(PoseArray, '/front/probe_detector/poses', self.on_front_dets,
                                 10)

    def _probes(self):
        with self.gt._lock:
            return {k: v[:3, 3].copy() for k, v in self.gt._probes.items()}

    def on_status(self, msg):
        self.elapsed = msg.elapsed
        self.strategy = msg.strategy
        if not self.status_rows or msg.elapsed - self.status_rows[-1][0] >= 1.0:
            self.status_rows.append([round(msg.elapsed, 2), int(msg.state), int(msg.reports),
                                     round(msg.belief_mass, 4), round(msg.belief_entropy, 2),
                                     round(msg.belief_mass_unseen, 4),
                                     round(msg.belief_mass_hidden, 4), round(msg.coverage, 4)])
        if self.ref is None:
            probes = self._probes()
            if probes:
                self.ref = probes
                with self.gt._lock:
                    self.ref_upright = {k: bool(abs(float(v[2, 2])) > 0.7)
                                        for k, v in self.gt._probes.items()}
                self.wall0 = time.monotonic()
                self.get_logger().info(f'odniesienie: {len(probes)} próbek')
        if msg.state in STATE_NAMES and not self.done:
            self.done = True
            self.finish(STATE_NAMES[msg.state], msg.detail, msg.elapsed)

    def _ev(self, name):
        return self.events.setdefault(name, {'first_in_frame': None, 'first_visible': None,
                                             'visible_time': 0.0, 'first_detected': None,
                                             'detections': 0})

    def _visibility(self, probes):
        k, d = self.cam_info, self.depth
        if k is None:
            return
        try:
            tf = self.tf.lookup_transform('map', self.get_parameter('camera_frame').value,
                                          Time())
        except tf2_ros.TransformException:
            return
        R, t = _quat_R(tf.transform.rotation), tf.transform.translation
        img = None
        if d is not None and d.encoding == '32FC1':
            img = np.frombuffer(d.data, np.float32).reshape(d.height, d.width)
        for name, p in probes.items():
            pc = R.T @ (np.asarray(p) - [t.x, t.y, t.z])
            if pc[2] < 0.3 or pc[2] > self.get_parameter('view_range').value:
                continue
            u, v = k.k[0] * pc[0] / pc[2] + k.k[2], k.k[4] * pc[1] / pc[2] + k.k[5]
            if not (0 <= u < k.width and 0 <= v < k.height):
                continue
            e = self._ev(name)
            if e['first_in_frame'] is None:
                e['first_in_frame'] = round(self.elapsed, 1)
            if img is None:
                continue
            iu, iv = int(u * d.width / k.width), int(v * d.height / k.height)
            patch = img[max(iv - 1, 0):iv + 2, max(iu - 1, 0):iu + 2]
            patch = patch[np.isfinite(patch) & (patch > 0)]
            if len(patch) and float(np.median(patch)) >= float(np.linalg.norm(pc)) - 0.05:
                if e['first_visible'] is None:
                    e['first_visible'] = round(self.elapsed, 1)
                e['visible_time'] += 0.5

    def on_front_dets(self, msg):
        if self.ref is None or not msg.poses:
            return
        try:
            tf = self.tf.lookup_transform('map', msg.header.frame_id, Time())
        except tf2_ros.TransformException:
            return
        R, t = _quat_R(tf.transform.rotation), tf.transform.translation
        probes = {**self.last, **self._probes()}
        rad = self.get_parameter('match_radius').value
        for pose in msg.poses:
            q = R @ [pose.position.x, pose.position.y, pose.position.z] + [t.x, t.y, t.z]
            for name, p in probes.items():
                if math.hypot(q[0] - p[0], q[1] - p[1]) <= rad:
                    e = self._ev(name)
                    e['detections'] += 1
                    if e['first_detected'] is None:
                        e['first_detected'] = round(self.elapsed, 1)

    def sample(self):
        if self.ref is None:
            return
        T = self.gt.robot_latest()
        if T is not None:
            x, y, z = T[:3, 3]
            if self.robot_rows:
                self.distance += math.hypot(x - self.robot_rows[-1][1], y - self.robot_rows[-1][2])
            self.robot_rows.append([round(self.elapsed, 2), round(float(x), 4), round(float(y), 4),
                                    round(float(z), 4),
                                    round(math.atan2(T[1, 0], T[0, 0]), 4),
                                    round(math.atan2(T[2, 1], T[2, 2]), 4),
                                    round(-math.asin(max(-1.0, min(1.0, T[2, 0]))), 4)])
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, T[2, 2]))))
            if tilt <= self.get_parameter('tip_angle').value:
                self.tilted_since = None
            elif self.tilted_since is None:
                self.tilted_since = self.elapsed
            elif (self.elapsed - self.tilted_since >= self.get_parameter('tip_time').value
                  and not self.done):
                self.done = True
                self.get_logger().warn(f'przewrotka: oś łazika {tilt:.0f}° od pionu w '
                                       f'({x:.2f}, {y:.2f}), t = {self.elapsed:.1f} s')
                self.finish('TIPPED', f'przewrotka w ({x:.2f}, {y:.2f}), {tilt:.0f}° od pionu',
                            self.tilted_since)
                return
        now = self._probes()
        self._visibility(now)
        for k in self.ref:
            if k not in now and k not in self.removed:
                self.removed[k] = round(self.elapsed, 1)
                self.get_logger().info(f'{k} usunięta (zebrana), t = {self.elapsed:.1f} s')
        for k in [k for k in self.removed if k in now]:
            del self.removed[k]
            self.get_logger().info(f'{k} z powrotem w świecie, t = {self.elapsed:.1f} s')
        self.last.update(now)
        for k, p in now.items():
            self.rows.append([round(self.elapsed, 2), k, *np.round(p, 4)])
            if k in self.ref:
                d = float(np.linalg.norm(p[:2] - self.ref[k][:2]))
                self.max_shift[k] = max(self.max_shift.get(k, 0.0), d)
                if d > self.moved_threshold and k not in self.moved:
                    self.moved[k] = (round(self.elapsed, 1), round(d, 3))
                    self.get_logger().warn(f'{k} przesunięta o {d:.3f} m '
                                           f'(t = {self.elapsed:.1f} s)')

    def on_report(self, msg):
        e = np.array([msg.estimate.x, msg.estimate.y])
        now = {**self.last, **self._probes()}

        def nearest(probes):
            if not probes:
                return None, math.inf
            k = min(probes, key=lambda n: np.linalg.norm(probes[n][:2] - e))
            return k, float(np.linalg.norm(probes[k][:2] - e))
        k_now, d_now = nearest(now)
        _, d_ref = nearest(self.ref or {})
        r = {'index': msg.index, 't': round(self.elapsed, 1), 'probe': k_now,
             'error_now': round(d_now, 3), 'error_ref': round(d_ref, 3),
             'pregrasp_reached': msg.pregrasp_reached, 'grasped': msg.grasped,
             'has_sample_pose': msg.has_sample_pose}
        self.reports.append(r)
        self.get_logger().info(f'zgłoszenie {r}')

    def finish(self, state: str, detail: str, elapsed: float):
        wall = time.monotonic() - self.wall0 if self.wall0 else None
        summary = {
            'state': state,
            'strategy': self.strategy,
            'seed': self.get_parameter('seed').value,
            'variant': self.get_parameter('variant').value,
            'detail': detail,
            'elapsed': round(elapsed, 1),
            'wall': None if wall is None else round(wall, 1),
            'rtf': None if not wall else round(self.elapsed / wall, 3),
            'reports': self.reports,
            'correct_0.15': len({r['probe'] for r in self.reports if r['error_now'] < 0.15}),
            'distance': round(self.distance, 1),
            'coverage': self.status_rows[-1][-1] if self.status_rows else None,
            'moved': self.moved,
            'removed': self.removed,
            'probe_events': self.events,
            'max_shift': {k: round(v, 3) for k, v in self.max_shift.items()},
            'reference': {k: np.round(v, 3).tolist() for k, v in (self.ref or {}).items()},
            'upright': self.ref_upright,
        }
        with open(os.path.join(self.out, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        with open(os.path.join(self.out, 'probes.csv'), 'w', newline='') as f:
            csv.writer(f).writerows([['t', 'probe', 'x', 'y', 'z']] + self.rows)
        with open(os.path.join(self.out, 'status.csv'), 'w', newline='') as f:
            csv.writer(f).writerows([['t', 'state', 'reports', 'belief_mass',
                                      'belief_entropy', 'mass_unseen', 'mass_hidden',
                                      'coverage']]
                                    + self.status_rows)
        with open(os.path.join(self.out, 'robot.csv'), 'w', newline='') as f:
            csv.writer(f).writerows([['t', 'x', 'y', 'z', 'yaw', 'roll', 'pitch']]
                                    + self.robot_rows)
        self.get_logger().info(f'koniec epizodu: {json.dumps(summary)}')


def main(args=None):
    rclpy.init(args=args)
    node = ProbeWatch()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
