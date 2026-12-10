import json
import math
import os
import subprocess
import threading
import time

from ament_index_python.packages import get_package_share_directory
import numpy as np
from probe_detector.infrastructure.gz_world_poses import GzWorldPoses
from probe_search.application.mission import CLUSTER_RADIUS, densest_cluster, onto_ground_plane
from probe_search.application.ports import SamplePose, Status
from probe_search.domain.terrain import HeightMap
from probe_search.infrastructure.arm_kinematics import ARM_JOINTS, ARM_ROOT, FINGERTIP_OFFSET
from probe_search.infrastructure.moveit_manipulator import MoveItManipulator
from probe_search.infrastructure.ros_conversions import detection_to_sample, transform_to_T
from probe_search_experiments.gz_service import remove_model
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image
import tf2_ros
from vision_msgs.msg import Detection3DArray


class GraspTest(Node):
    def __init__(self):
        super().__init__('grasp_test')
        P = self.declare_parameter
        P('output', '/tmp/grasp_test')
        P('world', 'empty')
        P('reach', [0.70])
        P('lateral_deg', [0.0, 30.0, -30.0])
        P('yaw_deg', [0.0, 45.0, 90.0])
        P('grasp_depth', 0.012)
        P('carry_scaling', 0.2)
        P('step_time', 1.2)
        P('offset', 0.0)
        P('upright', False)
        P('bury', 0.35)
        P('perceive', False)
        P('candidate_error', 0.1)
        P('scan_height', 0.5)
        P('dwell', 2.5)
        P('heightmap', os.path.join(get_package_share_directory('probe_search'), 'config', 'maps',
                                    'erc2025_heightmap.yaml'))
        P('seed', 0)
        P('ground_plane', True)
        P('fuse_close', False)
        P('grasp_miss', 0.0)
        P('rescan', False)

        def g(n):
            return self.get_parameter(n).value
        self.out, self.world = g('output'), g('world')
        os.makedirs(self.out, exist_ok=True)
        self.trials = [(r, la, yw) for r in g('reach') for la in g('lateral_deg')
                       for yw in g('yaw_deg')]
        self.prefix = 'probe_object_' if g('perceive') else 'gt_probe_'
        self.gt = GzWorldPoses(self.world, 'sirius', self.prefix)
        self.manip = MoveItManipulator(self, self.base_T, grasp_depth=g('grasp_depth'),
                                       carry_scaling=g('carry_scaling'),
                                       grasp_step_time=g('step_time'),
                                       scan_height=g('scan_height'))
        self.perceive = g('perceive')
        self.rng = np.random.default_rng(g('seed'))
        self.hm = HeightMap.load(g('heightmap')) if self.perceive else None
        self.tf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf, self)
        self._dets = []
        self._dets_lock = threading.Lock()
        self.create_subscription(Detection3DArray, '/wrist/probe_detector/detections',
                                 self._on_dets, 10)
        self._wrist_img = None
        self.create_subscription(Image, '/wrist/left/image_raw',
                                 lambda m: setattr(self, '_wrist_img', m), 2)
        self._n_meas = 0
        self.create_timer(0.05, self.manip.tick)
        self.sdf = os.path.join(get_package_share_directory('probe_supervisor'),
                                'objects', 'probe', 'probe.sdf')

    def base_T(self):
        return self.gt.robot_latest()

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def sleep(self, sec):
        t_end = self.now() + sec
        while rclpy.ok() and self.now() < t_end:
            time.sleep(0.02)

    def wait(self, timeout):
        t_end = self.now() + timeout
        while rclpy.ok() and self.manip.status() == Status.ACTIVE and self.now() < t_end:
            time.sleep(0.05)
        return self.manip.status()

    def probe(self, name):
        with self.gt._lock:
            T = self.gt._probes.get(name)
        return None if T is None else T.copy()

    def tip_world(self):
        T = self.base_T()
        tcp = self.manip._ik.tcp.fk(dict(zip(ARM_JOINTS, self.manip._q)))
        return (T @ np.r_[tcp[:3, 3] + tcp[:3, 2] * FINGERTIP_OFFSET, 1.0])[:3]

    def spawn(self, name, reach, lateral, yaw):
        T = self.base_T()
        psi = math.atan2(T[1, 0], T[0, 0])
        b = np.array([ARM_ROOT[0] + reach * math.cos(lateral), reach * math.sin(lateral), 0.0])
        p = T[:3, :3] @ b + T[:3, 3]
        if self.get_parameter('upright').value:
            with open(self.sdf) as f:
                sdf = f.read().replace('<model name="probe">',
                                       '<model name="probe">\n    <static>true</static>', 1)
            mesh_dir = os.path.join(os.path.dirname(self.sdf), 'meshes')
            sdf = sdf.replace('<uri>meshes/', f'<uri>file://{mesh_dir}/')
            z = self.ground_z(p[0], p[1]) + 0.1 - self.get_parameter('bury').value * 0.2
            subprocess.run(['ros2', 'run', 'ros_gz_sim', 'create', '-string', sdf, '-name', name,
                            '-x', f'{p[0]}', '-y', f'{p[1]}', '-z', f'{z}', '-Y', f'{psi + yaw}'],
                           capture_output=True, timeout=10)
            return p
        subprocess.run(['ros2', 'run', 'ros_gz_sim', 'create', '-file', self.sdf, '-name', name,
                        '-x', f'{p[0]}', '-y', f'{p[1]}', '-z', f'{p[2] + 0.08}',
                        '-R', f'{math.pi / 2}', '-P', '0', '-Y', f'{psi + yaw}'],
                       capture_output=True, timeout=10)
        return p

    def remove(self, name):
        remove_model(self.world, name)

    def _on_dets(self, msg):
        sps = [detection_to_sample(d.bbox.center) for d in msg.detections]
        with self._dets_lock:
            self._dets.append((self.now(), msg.header.frame_id, sps))

    def ground_z(self, x, y):
        if self.hm is None:
            return 0.0
        return float(self.hm.height_at(np.array([x]), np.array([y]))[0])

    def measure(self, truth_xy, near=0.3):
        with self._dets_lock:
            self._dets = []
        self.sleep(self.get_parameter('dwell').value)
        with self._dets_lock:
            frames = list(self._dets)
        self._last_raw = (len(frames), sum(bool(sps) for _, _, sps in frames))
        self._save_wrist_image()
        T = self.base_T()
        pts, axes, ang = [], [], None
        for _, frame, sps in frames:
            try:
                Tb = transform_to_T(self.tf.lookup_transform('base_link', frame, Time()))
            except tf2_ros.TransformException:
                continue
            Tw = T @ Tb
            ang = math.degrees(math.acos(max(-1.0, min(1.0, -float(Tw[2, 2])))))
            for sp in sps:
                w = SamplePose((Tw @ np.r_[sp.position, 1.0])[:3], Tw[:3, :3] @ sp.axis)
                if self.get_parameter('ground_plane').value:
                    w = onto_ground_plane(w, Tw[:3, 3], self.ground_z)
                p = w.position
                if np.hypot(p[0] - truth_xy[0], p[1] - truth_xy[1]) <= near:
                    pts.append(p)
                    axes.append(w.axis)
        self.get_logger().info(
            f'pomiar: prawda ({truth_xy[0]:.3f}, {truth_xy[1]:.3f}), łazik '
            f'({T[0, 3]:.3f}, {T[1, 3]:.3f}), '
            f', {len(frames)} klatek, detekcje: '
            + ' '.join(f'({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})' for p in pts[:12]))
        if not pts:
            return None, None, 0, ang
        sps = densest_cluster([SamplePose(p, a) for p, a in zip(pts, axes)], truth_xy,
                              CLUSTER_RADIUS)
        med = np.median([sp.position for sp in sps], axis=0)
        k = int(np.argmin([np.linalg.norm(sp.position - med) for sp in sps]))
        return med, sps[k].axis, len(sps), ang

    def _save_wrist_image(self):
        m = self._wrist_img
        if m is None:
            return
        import cv2
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
        if m.encoding == 'rgb8':
            img = img[..., ::-1]
        self._n_meas += 1
        cv2.imwrite(os.path.join(self.out, f'wrist_{self._n_meas:02d}.png'), img)

    def to_sample(self, p, a):
        T = self.base_T()
        dz = self.ground_z(p[0], p[1]) - self.ground_z(T[0, 3], T[1, 3])
        return SamplePose(np.asarray(p, float), np.asarray(a, float), ground_dz=dz)

    def run_perceive(self, k, name, T0):
        truth = T0[:3, 3]
        r = {}
        ang = self.rng.uniform(0, 2 * math.pi)
        cx = truth[0] + self.get_parameter('candidate_error').value * math.cos(ang)
        cy = truth[1] + self.get_parameter('candidate_error').value * math.sin(ang)
        T = self.base_T()
        self.manip.scan(cx, cy, self.ground_z(cx, cy) - T[2, 3])
        r['scan'] = self.wait(40.0).name
        if r['scan'] != 'SUCCEEDED':
            return r
        m1, a1, n1, ang1 = self.measure(truth[:2])
        r['scan_dets'], r['scan_cam_deg'] = n1, None if ang1 is None else round(ang1, 1)
        if m1 is None:
            return r
        r['scan_err_xy'] = round(float(np.hypot(*(m1[:2] - truth[:2]))), 4)
        r['scan_err_z'] = round(float(m1[2] - truth[2]), 4)
        r['scan_axis_vert'] = round(float(abs(a1[2]) / max(np.linalg.norm(a1), 1e-9)), 3)
        sp = self.to_sample(m1, a1)
        self.manip.pregrasp(sp)
        r['pregrasp'] = self.wait(40.0).name
        if r['pregrasp'] != 'SUCCEEDED':
            return r
        m2, a2, n2, ang2 = self.measure(truth[:2])
        r['close_dets'], r['close_cam_deg'] = n2, None if ang2 is None else round(ang2, 1)
        if m2 is not None:
            r['close_err_xy'] = round(float(np.hypot(*(m2[:2] - truth[:2]))), 4)
            r['close_err_z'] = round(float(m2[2] - truth[2]), 4)
            if self.get_parameter('fuse_close').value:
                sp = self.to_sample(np.median([m1, m2], axis=0), a1)
        miss = self.get_parameter('grasp_miss').value
        if miss:
            sp = self.to_sample(sp.position + np.array([0.0, miss, 0.0]), sp.axis)
        r['grasp_target_err_xy'] = round(float(np.hypot(*(sp.position[:2] - truth[:2]))), 4)
        self.manip.grasp(sp)
        r['grasp'] = self.wait(60.0).name
        r['jaws_after_lift'] = [round(float(v), 4) for v in self.manip._jaws]
        if self.get_parameter('rescan').value and r['grasp'] != 'SUCCEEDED':
            T = self.base_T()
            x, y = float(sp.position[0]), float(sp.position[1])
            self.manip.scan(x, y, self.ground_z(x, y) - T[2, 3])
            r['rescan'] = self.wait(40.0).name
            m3, _, n3, ang3 = self.measure(truth[:2])
            r['rescan_dets'], r['rescan_cam_deg'] = n3, None if ang3 is None else round(ang3, 1)
            r['rescan_frames'], r['rescan_frames_with_dets'] = self._last_raw
            if m3 is not None:
                r['rescan_err_xy'] = round(float(np.hypot(*(m3[:2] - truth[:2]))), 4)
        return r

    def run(self):
        while rclpy.ok() and (self.base_T() is None or self.manip._ik is None
                              or not self.manip.client.server_is_ready()):
            self.get_logger().info(
                f'czekam: poza łazika {self.base_T() is not None}, URDF '
                f'{self.manip._ik is not None}, move_group {self.manip.client.server_is_ready()}',
                throttle_duration_sec=10.0)
            time.sleep(0.2)
        self.get_logger().info(f'start: {len(self.trials)} prób')
        self.sleep(3.0)
        self.manip.stow()
        self.wait(30.0)
        results = []
        for k, (reach, lat, yaw) in enumerate(self.trials):
            name = f'{self.prefix}{k + 1}'
            with self.gt._lock:
                old = [n for n in self.gt._probes if n.startswith(self.prefix)]
            for n in old:
                self.remove(n)
            self.sleep(1.0)
            want = self.spawn(name, reach, math.radians(lat), math.radians(yaw))
            self.sleep(3.0)
            for _ in range(24):
                if self.probe(name) is not None:
                    break
                self.sleep(0.5)
            T0 = self.probe(name)
            r = {'trial': k, 'reach': reach, 'lateral_deg': lat, 'yaw_deg': yaw}
            if T0 is not None and np.hypot(*(T0[:2, 3] - want[:2])) > 0.05:
                T0 = None
                r['error'] = 'próbka nie w miejscu wstawienia'
            if T0 is None:
                r.setdefault('error', 'brak próbki')
                results.append(r)
                continue
            a = T0[:3, 2].copy()
            side = np.cross([0.0, 0.0, 1.0], a)
            side /= max(np.linalg.norm(side), 1e-9)
            off = self.get_parameter('offset').value * (1 if k % 2 == 0 else -1)
            sp = SamplePose(T0[:3, 3] + off * side, a)
            r['offset'] = off
            if self.perceive:
                r.update(self.run_perceive(k, name, T0))
            else:
                self.manip.pregrasp(sp)
                r['pregrasp'] = self.wait(40.0).name
            if self.perceive and r.get('grasp') is not None:
                T1 = self.probe(name)
                r['held_now'] = T1 is None
            elif not self.perceive and r['pregrasp'] == 'SUCCEEDED':
                self.manip.grasp(sp)
                r['grasp'] = self.wait(60.0).name
                r['jaws_after_lift'] = [round(float(v), 4) for v in self.manip._jaws]
                T1 = self.probe(name)
                if T1 is None:
                    r['probe_lost'] = 'po chwycie'
                else:
                    r['lift_dz'] = round(float(T1[2, 3] - T0[2, 3]), 3)
                    cos_tilt = min(1.0, abs(float(T1[:3, 2] @ T0[:3, 2])))
                    r['tilt_deg'] = round(math.degrees(math.acos(cos_tilt)), 1)
            self.manip.stow()
            r['stow'] = self.wait(60.0).name
            self.sleep(1.0)
            T2 = self.probe(name)
            if T2 is not None:
                r['probe_after_stow'] = np.round(T2[:3, 3], 3).tolist()
                r['tip_after_stow'] = np.round(self.tip_world(), 3).tolist()
            r['held_after_stow'] = bool(T2 is not None and
                                        np.linalg.norm(T2[:3, 3] - self.tip_world()) < 0.15)
            if self.perceive:
                r['held_after_stow'] = T2 is None and r.get('grasp') == 'SUCCEEDED'
            self.get_logger().info(f'próba {r}')
            results.append(r)
            self.remove(name)
            self.manip._holding = False
            self.manip._attach_probe(False)
            self.sleep(1.0)
        summary = {'params': {n: self.get_parameter(n).value for n in
                              ('grasp_depth', 'carry_scaling', 'step_time', 'offset',
                               'upright', 'perceive', 'candidate_error', 'scan_height',
                               'bury', 'reach', 'lateral_deg', 'yaw_deg', 'seed')},
                   'held': sum(r.get('held_after_stow', False) for r in results),
                   'grasped': sum(r.get('grasp') == 'SUCCEEDED' for r in results),
                   'trials': results}
        with open(os.path.join(self.out, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=1)
        self.get_logger().info(f'koniec: utrzymane {summary["held"]}/{len(results)}, '
                               f'chwycone {summary["grasped"]}/{len(results)}')


def main(args=None):
    rclpy.init(args=args)
    node = GraspTest()
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
