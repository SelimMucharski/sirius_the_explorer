from collections import deque
import os
import threading
import time

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
import numpy as np
from probe_search.application.mission import Mission
from probe_search.application.ports import Frame, Report, Reporter, SamplePose
from probe_search.application.world import build_world
from probe_search.domain.candidates import find_candidates
from probe_search.domain.params import flatten, from_flat, SearchParams, with_section
from probe_search.domain.strategies import make_strategy
from probe_search.domain.strategies.base import OBSERVE
from probe_search.domain.terrain import HeightMap
from probe_search.domain.travel import obstacle_mask
from probe_search.domain.traversability import TraversabilityMap
from probe_search.domain.visibility import DepthImage
from probe_search.infrastructure.moveit_manipulator import MoveItManipulator
from probe_search.infrastructure.nav2_navigator import Nav2Navigator
from probe_search.infrastructure.ros_conversions import (
    detection_to_sample, optical_camera_pose, T_to_q, transform_to_T, yaw_to_quat)
from probe_search_interfaces.msg import MissionStatus, SampleReport
import py_trees_ros
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.lifecycle import Node as LifecycleNode
from rclpy.lifecycle import State as LcState
from rclpy.lifecycle import TransitionCallbackReturn
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import Marker, MarkerArray

NODE_PARAMS = {
    'heightmap': 'maps/erc2025_heightmap.yaml',
    'traversability_map': 'maps/erc2025_base_traversability.yaml',
    'cache_dir': '~/.cache/probe_search',
    'arm_velocity_scaling': 0.5,
    'arm_carry_scaling': 0.2,
    'map_frame': 'map',
    'base_frame': 'base_link',
    'odom_frame': 'odom',
    'front_topic': '/front/probe_detector/detections',
    'wrist_topic': '/wrist/probe_detector/detections',
    'front_rate': 5.0,
    'wrist_rate': 5.0,
    'step_rate': 5.0,
    'status_period': 1.0,
    'belief_period': 2.0,
    'tf_timeout': 0.2,
    'tf_wait': 2.0,
    'probe_object': True,
    'bt_snapshots': True,
    'costmap_topic': '/global_costmap/costmap',
    'obstacle_cost': 99,
    'obstacle_period': 2.0,
    'front_depth_topic': '/front/depth/image_raw',
    'front_depth_info_topic': '/front/depth/camera_info',
    'depth_stride': 4,
    'depth_max_dt': 1.0,
    'depth_scale': 0.001,
    'obstacle_points_topic': '/front/obstacles',
    'obstacle_points_period': 0.5,
    'low_obstacle_points_topic': '/front/low_obstacles',
}


class RosReporter(Reporter):
    def __init__(self, node, publisher, frame):
        self.node, self.pub, self.frame = node, publisher, frame

    def report(self, r: Report):
        m = SampleReport()
        m.header.frame_id = self.frame
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.index = r.index
        m.estimate.x, m.estimate.y, m.estimate.z = float(r.x), float(r.y), float(r.z)
        m.probability, m.threshold = float(r.probability), float(r.threshold)
        x, y, psi = r.robot
        m.robot_pose.position.x, m.robot_pose.position.y = float(x), float(y)
        o = m.robot_pose.orientation
        o.x, o.y, o.z, o.w = yaw_to_quat(psi)
        if r.sample_pose is not None:
            m.has_sample_pose = True
            p = r.sample_pose.position
            m.sample_pose.position.x, m.sample_pose.position.y, m.sample_pose.position.z = (
                float(v) for v in p)
            a = r.sample_pose.axis / np.linalg.norm(r.sample_pose.axis)
            z = np.array([0.0, 0.0, 1.0])
            v, c = np.cross(z, a), float(z @ a)
            q = np.r_[v, 1.0 + c] if c > -0.999999 else np.array([1.0, 0.0, 0.0, 0.0])
            q /= np.linalg.norm(q)
            o = m.sample_pose.orientation
            o.x, o.y, o.z, o.w = (float(v) for v in q)
        m.pregrasp_reached = bool(r.pregrasp_reached)
        m.grasped = bool(r.grasped)
        self.pub.publish(m)


class SearchNode(LifecycleNode):
    def __init__(self, **kwargs):
        super().__init__('probe_search', **kwargs)
        self._search_keys = list(flatten(SearchParams()))
        for k, v in flatten(SearchParams()).items():
            self.declare_parameter(k, v)
        for k, v in NODE_PARAMS.items():
            self.declare_parameter(k, v)
        self.mission = None
        self._bt = None
        self._bt_used = False
        self._subs, self._timers, self._pubs = [], [], {}
        self._last = {'front': -1e9, 'wrist': -1e9}
        self._started = False
        self._queue = deque()
        self._depths = deque(maxlen=20)
        self._depths_lock = threading.Lock()
        self._depth_node = None
        self._depth_exec = None
        self._depth_miss = {'none': 0, 'dt': 0, 'tf': 0}
        self._depth_K = None
        self._points_t = {}
        self._stats = {c: {'frames': 0, 'with_dets': 0, 'dets': 0, 'dropped': 0, 'depth': 0}
                       for c in ('front', 'wrist')}

    def P(self, name):
        return self.get_parameter(name).value

    def on_configure(self, state: LcState) -> TransitionCallbackReturn:
        try:
            params = from_flat({k: self.P(k) for k in self._search_keys})
            config = os.path.join(get_package_share_directory('probe_search'), 'config')
            for sec in ('detector', 'wrist_detector'):
                cf = getattr(params, sec).calibration_file
                if cf and not os.path.isabs(cf):
                    params = with_section(params, sec, calibration_file=os.path.join(config, cf))
            path, trav = (p if not p or os.path.isabs(p) else os.path.join(config, p)
                          for p in (self.P('heightmap'), self.P('traversability_map')))
            t0 = time.monotonic()
            world = build_world(params, HeightMap.load(path),
                                os.path.expanduser(self.P('cache_dir')),
                                TraversabilityMap.load(trav) if trav else None)
        except Exception as e:
            self.get_logger().error(f'konfiguracja nieudana: {e}')
            return TransitionCallbackReturn.FAILURE
        self.get_logger().info(
            f'świat: {world.grid.width}x{world.grid.height} komórek po {world.grid.res} m, '
            f'{len(world.views)} póz obserwacji (prekomputacja {world.views.build_time:.1f} s), '
            f'przejezdne {world.travel.traversable.mean():.0%}, {time.monotonic() - t0:.1f} s')

        self.tf = Buffer(cache_time=Duration(seconds=30))
        self.tf_listener = TransformListener(self.tf, self, spin_thread=True)
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._pubs = {
            'report': self.create_lifecycle_publisher(SampleReport, '~/report', reliable),
            'status': self.create_lifecycle_publisher(MissionStatus, '~/status', 10),
            'belief': self.create_lifecycle_publisher(OccupancyGrid, '~/belief', latched),
            'markers': self.create_lifecycle_publisher(MarkerArray, '~/markers', 10)}
        nav = Nav2Navigator(self, self.robot_q, self.P('map_frame'),
                            xy_tol=0.08, yaw_tol=0.06)
        manip = None
        if params.mission.use_wrist:
            manip = MoveItManipulator(self, self.base_T, params.wrist.scan_height,
                                      params.wrist.pregrasp_height,
                                      params.camera.target_height,
                                      probe_object=self.P('probe_object'),
                                      grasp_depth=params.wrist.grasp_depth,
                                      map_frame=self.P('map_frame'),
                                      velocity_scaling=self.P('arm_velocity_scaling'),
                                      carry_scaling=self.P('arm_carry_scaling'),
                                      local_base_fn=self.base_T_local)
        reporter = RosReporter(self, self._pubs['report'], self.P('map_frame'))
        self.mission = Mission(world, make_strategy(params), nav, reporter, manip,
                               log=self.get_logger().info)
        self._setup_snapshots()
        return TransitionCallbackReturn.SUCCESS

    def _setup_snapshots(self):
        if not self.P('bt_snapshots'):
            return
        if self._bt_used:
            self.get_logger().warn('migawki drzewa tylko przy pierwszej konfiguracji węzła')
            return
        self._bt_used = True
        self._bt = py_trees_ros.trees.BehaviourTree(self.mission.tree)
        self._bt.setup(node=self, timeout=5.0)
        self.mission.tick = self._bt.tick
        self.get_logger().info('drzewo zachowań: py-trees-tree-viewer albo '
                               'py-trees-tree-watcher (węzeł /probe_search)')

    def on_activate(self, state: LcState) -> TransitionCallbackReturn:
        self._subs = [
            self.create_subscription(Detection3DArray, self.P('front_topic'),
                                     lambda m: self._on_dets('front', m), 10),
            self.create_subscription(Detection3DArray, self.P('wrist_topic'),
                                     lambda m: self._on_dets('wrist', m), 10)]
        occ = self.mission.p.occlusion
        if occ.depth and self.P('front_depth_topic'):
            self._start_depth_node()
        for name in ('obstacle_points_topic', 'low_obstacle_points_topic'):
            if occ.obstacles and self.P(name):
                self._subs.append(self.create_subscription(
                    PointCloud2, self.P(name),
                    lambda m, t=self.P(name): self._on_obstacle_points(m, t),
                    qos_profile_sensor_data))
        if self.P('costmap_topic'):
            self._obstacles_t = -float('inf')
            self._subs.append(self.create_subscription(
                OccupancyGrid, self.P('costmap_topic'), self._on_costmap, 1))
        self._timers = [
            self.create_timer(1.0 / self.P('step_rate'), self._step),
            self.create_timer(self.P('status_period'), self._publish_status),
            self.create_timer(self.P('belief_period'), self._publish_belief),
            self.create_timer(0.05, self._process_queue),
            self.create_timer(0.05, self._tick_adapters),
            self.create_timer(30.0, self._log_stats)]
        return super().on_activate(state)

    def on_deactivate(self, state: LcState) -> TransitionCallbackReturn:
        for s in self._subs:
            self.destroy_subscription(s)
        for t in self._timers:
            self.destroy_timer(t)
        self._subs, self._timers = [], []
        self._stop_depth_node()
        if self.mission is not None:
            self.mission.nav.cancel()
        return super().on_deactivate(state)

    def on_cleanup(self, state: LcState) -> TransitionCallbackReturn:
        if self._bt is not None:
            self._bt.shutdown(destroy_node=False)
            self._bt = None
        for pub in self._pubs.values():
            self.destroy_lifecycle_publisher(pub)
        self._pubs, self.mission = {}, None
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: LcState) -> TransitionCallbackReturn:
        return TransitionCallbackReturn.SUCCESS

    def _lookup(self, frame, stamp=None):
        try:
            tf = self.tf.lookup_transform(
                self.P('map_frame'), frame, stamp or Time(),
                Duration(seconds=self.P('tf_timeout')) if stamp else Duration())
        except TransformException as e:
            self.get_logger().warn(f'TF {frame}: {e}', throttle_duration_sec=5.0)
            return None
        return transform_to_T(tf)

    def base_T(self):
        return self._lookup(self.P('base_frame'))

    def base_T_local(self):
        try:
            return transform_to_T(self.tf.lookup_transform(
                self.P('odom_frame'), self.P('base_frame'), Time()))
        except TransformException:
            return None

    def robot_q(self):
        T = self.base_T()
        return None if T is None else T_to_q(T)

    def _on_dets(self, cam, msg: Detection3DArray):
        if self.mission is None or self.mission.finished or not self._started:
            return
        t = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if t - self._last[cam] < 1.0 / self.P(f'{cam}_rate'):
            return
        self._last[cam] = t
        self._queue.append((cam, msg))

    def _process_queue(self):
        map_frame = self.P('map_frame')
        now = self.get_clock().now().nanoseconds * 1e-9
        keep = deque()
        while self._queue:
            cam, msg = self._queue.popleft()
            stamp = Time.from_msg(msg.header.stamp)
            if self.tf.can_transform(map_frame, msg.header.frame_id, stamp):
                self._apply(cam, msg, stamp)
            elif now - stamp.nanoseconds * 1e-9 > self.P('tf_wait'):
                self._stats[cam]['dropped'] += 1
            else:
                keep.append((cam, msg))
        self._queue = keep

    def _apply(self, cam, msg, stamp):
        try:
            T = transform_to_T(self.tf.lookup_transform(self.P('map_frame'),
                                                        msg.header.frame_id, stamp))
        except TransformException:
            self._stats[cam]['dropped'] += 1
            return
        T_loc = base_z = None
        if cam == 'wrist':
            try:
                base_z = float(self.tf.lookup_transform(
                    self.P('map_frame'), self.P('base_frame'), stamp).transform.translation.z)
            except TransformException:
                pass
            try:
                T_loc = transform_to_T(self.tf.lookup_transform(
                    self.P('odom_frame'), msg.header.frame_id, stamp))
            except TransformException:
                pass
        poses = []
        for d in msg.detections:
            sp = detection_to_sample(d.bbox.center)
            loc = (None, None) if T_loc is None else (
                T_loc[:3, :3] @ sp.position + T_loc[:3, 3], T_loc[:3, :3] @ sp.axis)
            poses.append(SamplePose(T[:3, :3] @ sp.position + T[:3, 3], T[:3, :3] @ sp.axis,
                                    *loc))
        dets = np.array([sp.position for sp in poses]).reshape(-1, 3)
        st = self._stats[cam]
        st['frames'] += 1
        st['with_dets'] += bool(len(poses))
        st['dets'] += len(poses)
        t = stamp.nanoseconds * 1e-9
        frame = Frame(t, optical_camera_pose(T), dets, poses,
                      self._depth_at(t) if cam == 'front' else None, base_z)
        st['depth'] += frame.depth is not None
        if cam == 'front':
            self.mission.on_front_frame(frame)
        else:
            self.mission.on_wrist_frame(frame)

    def _log_stats(self):
        if self._started:
            self.get_logger().info('klatki ' + ', '.join(
                f'{cam}: {s["frames"]} (z detekcjami {s["with_dets"]}, detekcji {s["dets"]}, '
                f'odrzucone {s["dropped"]}, z głębią {s["depth"]})'
                for cam, s in self._stats.items())
                + f', zasłonięte w głębi {self._hidden_share()}'
                + ', bez głębi: brak {none}, za daleko w czasie {dt}, bez TF {tf}'.format(
                    **self._depth_miss)
                + ', masa beliefu: nieobejrzane {:.3f}, ukryte w obejrzanych {:.3f}, '
                  'reszta {:.3f}'.format(*self.mission.belief.mass_split())
                + f', w kolejce {len(self._queue)}, timery: nav {self.mission.nav.ticks}'
                + (f', ramię {self.mission.manip.ticks}' if self.mission.manip else ''))

    def _hidden_share(self) -> str:
        checked, hidden = self.mission.w.vis.depth_stats
        return f'{hidden / checked:.0%} z {checked} komórek' if checked else '-'

    def _tick_adapters(self):
        self.mission.nav.tick()
        if self.mission.manip is not None:
            self.mission.manip.tick()

    def _ready(self) -> bool:
        if self._started:
            return True
        waiting = []
        if not self.mission.nav.client.server_is_ready():
            waiting.append('navigate_through_poses')
        if self.mission.manip is not None:
            waiting += self.mission.manip.missing()
        if waiting:
            self.get_logger().info(f'czekam na: {", ".join(waiting)}', throttle_duration_sec=10.0)
            return False
        self._started = True
        return True

    def _start_depth_node(self):
        if self._depth_node is not None:
            return
        node = rclpy.create_node('probe_search_depth', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', value=self.P('use_sim_time'))])
        node.create_subscription(CameraInfo, self.P('front_depth_info_topic'),
                                 self._on_depth_info, qos_profile_sensor_data)
        node.create_subscription(Image, self.P('front_depth_topic'), self._on_depth,
                                 qos_profile_sensor_data)
        ex = SingleThreadedExecutor()
        ex.add_node(node)
        threading.Thread(target=ex.spin, daemon=True).start()
        self._depth_node, self._depth_exec = node, ex

    def _stop_depth_node(self):
        if self._depth_node is None:
            return
        self._depth_exec.shutdown()
        self._depth_node.destroy_node()
        self._depth_node = self._depth_exec = None

    def _on_depth_info(self, msg: CameraInfo):
        k = self.P('depth_stride')
        self._depth_K = (msg.k[0] / k, msg.k[4] / k, msg.k[2] / k, msg.k[5] / k)

    def _on_depth(self, msg: Image):
        if self.mission is None or self.mission.finished:
            return
        k = self.P('depth_stride')
        if msg.encoding == '16UC1':
            d = np.frombuffer(msg.data, np.uint16).reshape(msg.height, -1)[::k, ::k] \
                * self.P('depth_scale')
        elif msg.encoding == '32FC1':
            d = np.frombuffer(msg.data, np.float32).reshape(msg.height, -1)[::k, ::k]
        else:
            self.get_logger().error(f'głębia: nieobsługiwane kodowanie {msg.encoding}',
                                    once=True)
            return
        with self._depths_lock:
            self._depths.append((Time.from_msg(msg.header.stamp).nanoseconds * 1e-9,
                                 d.astype(np.float32), msg.header.frame_id))

    def _depth_at(self, t: float):
        with self._depths_lock:
            depths = list(self._depths)
        if not depths or self._depth_K is None:
            self._depth_miss['none'] += 1
            return None
        near = sorted((e for e in depths if abs(e[0] - t) <= self.P('depth_max_dt')),
                      key=lambda e: abs(e[0] - t))
        if not near:
            self._depth_miss['dt'] += 1
            return None
        for td, d, frame in near:
            try:
                T = transform_to_T(self.tf.lookup_transform(
                    self.P('map_frame'), frame, Time(nanoseconds=int(td * 1e9))))
                break
            except TransformException:
                continue
        else:
            self._depth_miss['tf'] += 1
            return None
        return DepthImage(d, *self._depth_K, T[:3, 3].copy(), T[:3, :3].copy())

    def _on_obstacle_points(self, msg: PointCloud2, topic: str):
        if self.mission is None or self.mission.finished:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self._points_t.get(topic, -float('inf')) < self.P('obstacle_points_period'):
            return
        try:
            T = transform_to_T(self.tf.lookup_transform(
                self.P('map_frame'), msg.header.frame_id, Time.from_msg(msg.header.stamp)))
        except TransformException:
            return
        self._points_t[topic] = now
        p = point_cloud2.read_points_numpy(msg, field_names=('x', 'y', 'z'))
        if len(p):
            self.mission.on_obstacle_points(p @ T[:3, :3].T + T[:3, 3])

    def _on_costmap(self, msg: OccupancyGrid):
        if self.mission is None or self.mission.finished:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self._obstacles_t < self.P('obstacle_period'):
            return
        if msg.header.frame_id != self.P('map_frame'):
            self.get_logger().warn(f'costmapa w ramce {msg.header.frame_id}, oczekiwana '
                                   f'{self.P("map_frame")} - pominięta',
                                   throttle_duration_sec=30.0)
            return
        self._obstacles_t = now
        info = msg.info
        cost = np.asarray(msg.data, np.int8).reshape(info.height, info.width)
        self.mission.on_obstacles(obstacle_mask(
            cost, info.origin.position.x, info.origin.position.y, info.resolution,
            self.mission.w.travel.grid, self.P('obstacle_cost')))

    def _step(self):
        q = self.robot_q()
        if q is None or self.mission is None or not self._ready():
            return
        was_finished = self.mission.finished
        t0 = time.monotonic()
        self.mission.step(self.get_clock().now().nanoseconds * 1e-9, q)
        if time.monotonic() - t0 > 0.5:
            self.get_logger().warn(f'krok misji {time.monotonic() - t0:.2f} s')
        if self.mission.finished and not was_finished:
            self._publish_status()
            self._publish_belief()

    def _publish_status(self):
        if self.mission is None:
            return
        s = self.mission.status()
        m = MissionStatus()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = self.P('map_frame')
        m.state, m.strategy, m.reports = s['state'], s['strategy'], s['reports']
        m.elapsed, m.belief_mass = float(s['elapsed']), float(s['belief_mass'])
        m.belief_entropy, m.detail = float(s['belief_entropy']), s['detail']
        m.belief_mass_unseen = float(s['belief_mass_unseen'])
        m.belief_mass_hidden = float(s['belief_mass_hidden'])
        m.coverage = float(s['coverage'])
        self._pubs['status'].publish(m)

    def _publish_belief(self):
        if self.mission is None:
            return
        b, g = self.mission.belief, self.mission.w.grid
        msg = OccupancyGrid()
        msg.header.frame_id = self.P('map_frame')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = float(g.res)
        msg.info.width, msg.info.height = g.width, g.height
        msg.info.origin.position.x, msg.info.origin.position.y = g.origin_x, g.origin_y
        msg.info.origin.orientation.w = 1.0
        p = b.p
        scale = max(float(p[b.active].max()) if b.active.any() else 0.0, 1e-6)
        data = np.where(b.active, np.round(100.0 * p / scale), -1).astype(np.int8)
        msg.data = data.tolist()
        self._pubs['belief'].publish(msg)
        self._publish_markers()

    def _publish_markers(self):
        frame = self.P('map_frame')
        arr = MarkerArray()
        arr.markers.append(Marker(action=Marker.DELETEALL))
        cands = find_candidates(self.mission.belief, self.mission.p.candidates)
        for i, c in enumerate(cands[:20]):
            for kind, mtype in ((0, Marker.CYLINDER), (1, Marker.TEXT_VIEW_FACING)):
                m = Marker(type=mtype, action=Marker.ADD, ns='candidates', id=2 * i + kind)
                m.header.frame_id = frame
                m.pose.position.x, m.pose.position.y = c.x, c.y
                m.pose.orientation.w = 1.0
                if kind == 0:
                    m.scale.x = m.scale.y = 0.3
                    m.scale.z = 0.05
                    m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.5, 0.0, 0.3 + 0.7 * c.mass
                else:
                    m.pose.position.z = 0.4
                    m.scale.z = 0.2
                    m.text = f'{c.mass:.2f}'
                    m.color.r = m.color.g = m.color.b = m.color.a = 1.0
                arr.markers.append(m)
        for r in self.mission.reports:
            m = Marker(type=Marker.CUBE, action=Marker.ADD, ns='reports', id=r.index)
            m.header.frame_id = frame
            m.pose.position.x, m.pose.position.y, m.pose.position.z = r.x, r.y, r.z
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.15
            m.color.g, m.color.a = 1.0, 0.9
            arr.markers.append(m)
        arr.markers += self._plan_markers(frame)
        self._pubs['markers'].publish(arr)

    def _plan_markers(self, frame):
        a = self.mission.action
        if a is None:
            return []
        poses = list(a.plan) or [(a.x, a.y, a.yaw)]
        hm = self.mission.w.heightmap
        out, line = [], Marker(type=Marker.LINE_STRIP, action=Marker.ADD, ns='plan', id=0)
        line.header.frame_id = frame
        line.pose.orientation.w = 1.0
        line.scale.x = 0.04
        line.color.r, line.color.g, line.color.b, line.color.a = 0.2, 0.6, 1.0, 0.8
        for k, (x, y, yaw) in enumerate(poses):
            z = float(hm.height_at(x, y)) + 0.3
            line.points.append(Point(x=float(x), y=float(y), z=z))
            fade = 1.0 / (1 + k)
            for kind, mtype in ((0, Marker.ARROW), (1, Marker.TEXT_VIEW_FACING)):
                m = Marker(type=mtype, action=Marker.ADD, ns='plan', id=1 + 2 * k + kind)
                m.header.frame_id = frame
                m.pose.position.x, m.pose.position.y, m.pose.position.z = float(x), float(y), z
                if kind == 0:
                    o = m.pose.orientation
                    o.x, o.y, o.z, o.w = yaw_to_quat(yaw)
                    m.scale.x, m.scale.y, m.scale.z = 0.6, 0.12, 0.12
                    m.color.r, m.color.g, m.color.b = 0.2, 0.6, 1.0
                    m.color.a = 0.4 + 0.6 * fade
                else:
                    m.pose.orientation.w = 1.0
                    m.pose.position.z = z + 0.3
                    m.scale.z = 0.25
                    m.text = str(k + 1) if a.kind == OBSERVE else 'dojazd'
                    m.color.r = m.color.g = m.color.b = m.color.a = 1.0
                out.append(m)
        if len(poses) > 1:
            out.append(line)
        return out


def main(args=None):
    rclpy.init(args=args)
    node = SearchNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
