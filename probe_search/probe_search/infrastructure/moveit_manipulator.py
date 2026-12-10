import math
import threading

from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PointStamped, Pose
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (AttachedCollisionObject, CollisionObject, Constraints,
                             JointConstraint, MoveItErrorCodes, PlanningScene, RobotState)
from moveit_msgs.srv import GetStateValidity
import numpy as np
from probe_search.application.ports import Manipulator, SamplePose, Status
from probe_search.infrastructure.arm_kinematics import ARM_JOINTS, ArmIK, FINGERTIP_OFFSET
from probe_search.infrastructure.arm_kinematics import STOW as STOW_Q
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

GROUND_PLANE_Z = 0.01
ARM_ROOT_X = 0.1145
GRIPPER_JOINTS = ['joint_gripper_left', 'joint_gripper_right']
GRIPPER_OPEN = 0.0326
GRIPPER_CLOSED = 0.0
JOINT_TOL = 0.002
PROBE_ID = 'target_probe'
GRASP = 'chwyt'
STOW = 'pozycja transportowa'
ESCAPE = 'uniesienie z kolizji'
ESCAPE_HEIGHTS = (0.04, 0.08, 0.12)
GRASP_STEPS = 4
CLOSE_TIME = 2.5
ATTACH_TIMEOUT = 5.0
HOLD_SQUEEZE = 0.001
GRIP_POINT_DEPTH = 0.02
HOLD_GAP = (0.02, 0.045)
TOUCH_LINKS = ['gripper_left', 'gripper_right', 'tcp_connector', 'wrist_camera']
PROBE_RADIUS = 0.015 + 0.01
PROBE_LENGTH = 0.20 + 0.02
AXIS_ABOVE_GROUND = (0.0, 0.045)
UPRIGHT_COS = 0.7
UPRIGHT_CLEARANCE = 0.04
UPRIGHT_EXPOSED = (0.05, 0.20)
UPRIGHT_TIP_ABOVE_GROUND = 0.02
GUARD_TILT_DEG = 0.8
GUARD_ABOVE_TIP = 0.01
GUARD_RETRY_RADIUS = 0.05
UPRIGHT_MIN_EXPOSED = 0.15
UPRIGHT_TIPS = (UPRIGHT_TIP_ABOVE_GROUND, 0.035, 0.05)
REACH_SHIFTS = tuple(np.arange(-0.18, 0.151, 0.03))
QUICK_STARTS = 4
SCAN_OBSTACLE = (0.04, 0.25)


def _quat_z_to(axis):
    a = np.asarray(axis, float) / max(np.linalg.norm(axis), 1e-9)
    c = float(a[2])
    if c < -0.999999:
        return 1.0, 0.0, 0.0, 0.0
    v = np.cross([0.0, 0.0, 1.0], a)
    q = np.r_[v, 1.0 + c]
    q /= np.linalg.norm(q)
    return tuple(float(x) for x in q)


class MoveItManipulator(Manipulator):
    def __init__(self, node, base_pose_fn, scan_height=0.6, pregrasp_height=0.12,
                 target_height=0.03, group='arm', action='move_action',
                 planning_time=5.0, velocity_scaling=0.5, probe_object=True,
                 base_frame='base_link', grasp_depth=0.005, map_frame='map',
                 carry_scaling=0.2, grasp_step_time=1.2, local_base_fn=None):
        self.node = node
        self.base_pose_fn = base_pose_fn
        self.scan_height = scan_height
        self.pregrasp_height = pregrasp_height
        self.target_height = target_height
        self.group = group
        self.planning_time = planning_time
        self.velocity_scaling = velocity_scaling
        self.client = ActionClient(node, MoveGroup, action)
        self._ik = None
        self._q = np.array(STOW_Q, float)
        self._escaped = False
        self._last_move = None
        self._retry = None
        self._st = Status.IDLE
        self._seq = 0
        self._lock = threading.Lock()
        self._ready_goal = None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(String, '/robot_description', self._on_urdf, latched)
        node.create_subscription(JointState, '/joint_states', self._on_joints, 10)
        self._gripper_client = ActionClient(node, FollowJointTrajectory,
                                            '/gripper_controller/follow_joint_trajectory')
        self.probe_object = probe_object
        self.base_frame = base_frame
        self._scene_pub = node.create_publisher(PlanningScene, '/planning_scene', 10)
        self._has_probe = False
        self.grasp_depth = grasp_depth
        self.local_base_fn = local_base_fn
        self.carry_scaling = carry_scaling
        self.grasp_step_time = grasp_step_time
        self.map_frame = map_frame
        self._jaws = np.zeros(2)
        self._pregrasp_ctx = None
        self._reach_hint = None
        self._unreachable = False
        self._solving = False
        self._grasp = None
        self._unguarded_xy = None
        self._holding = False
        self._traj = ActionClient(node, FollowJointTrajectory,
                                  '/manip_controller/follow_joint_trajectory')
        self._stored_pub = node.create_publisher(PointStamped, '~/sample_stored', 10)
        self._grasped_pub = node.create_publisher(PointStamped, '~/sample_grasped', 10)
        self._released_pub = node.create_publisher(PointStamped, '~/sample_released', 10)
        node.create_subscription(Bool, '~/sample_attached', self._on_attached, 10)
        self._attach_ack = None
        self._sim_held = False
        self._validity = node.create_client(GetStateValidity, '/check_state_validity')
        self._joint_state = None
        self._goal_q = {}
        self.ticks = 0

    def missing(self):
        out = [n for n, c in (('move_group', self.client), ('manip_controller', self._traj),
                              ('gripper_controller', self._gripper_client))
               if not c.server_is_ready()]
        js = self._joint_state
        if js is None or not all(j in js.name for j in ARM_JOINTS + GRIPPER_JOINTS):
            out.append('joint_states ramienia')
        return out

    def _on_urdf(self, msg):
        if self._ik is None:
            self._ik = ArmIK(msg.data)

    def _on_joints(self, msg):
        self._joint_state = msg
        idx = {n: i for i, n in enumerate(msg.name)}
        if all(j in idx for j in ARM_JOINTS):
            self._q = np.array([msg.position[idx[j]] for j in ARM_JOINTS])
        if all(j in idx for j in GRIPPER_JOINTS):
            self._jaws = np.array([msg.position[idx[j]] for j in GRIPPER_JOINTS])

    def _to_base(self, p_map, v_map=None, with_down=False):
        T = self.base_pose_fn()
        if T is None:
            return (None, None, None) if with_down else (None, None)
        Ti = np.linalg.inv(T)
        p = (Ti @ np.r_[p_map, 1.0])[:3]
        v = None if v_map is None else Ti[:3, :3] @ np.asarray(v_map, float)
        if with_down:
            return p, v, Ti[:3, :3] @ np.array([0.0, 0.0, -1.0])
        return p, v

    def _sample_to_base(self, sample: SamplePose):
        T = self.local_base_fn() if (self.local_base_fn is not None
                                     and sample.local_position is not None) else None
        if T is None:
            p, a, down = self._to_base(sample.position, sample.axis, with_down=True)
        else:
            Ti = np.linalg.inv(T)
            p, a = (Ti @ np.r_[sample.local_position, 1.0])[:3], Ti[:3, :3] @ sample.local_axis
            Tm = self.base_pose_fn()
            R = (Ti if Tm is None else np.linalg.inv(Tm))[:3, :3]
            down = R @ np.array([0.0, 0.0, -1.0])
        if p is not None and abs(float(a @ down)) / max(np.linalg.norm(a), 1e-9) > UPRIGHT_COS:
            return p, a, down
        g = self._ground_h(sample)
        if p is not None and g is not None:
            up = -np.asarray(down, float)
            h = float(up @ p)
            lo, hi = (g + d for d in AXIS_ABOVE_GROUND)
            if not lo <= h <= hi:
                self.node.get_logger().info(
                    f'chwyt: oś próbki {100 * h:+.1f} cm (pomiar), grunt pod nią '
                    f'{100 * g:+.1f} cm - przycięta do pasa nad gruntem')
                p = p + up * (float(np.clip(h, lo, hi)) - h)
        return p, a, down

    def _ground_h(self, sample: SamplePose):
        T = self.base_pose_fn() if sample.ground_z is not None else None
        if T is not None:
            return float(sample.ground_z - T[2, 3])
        return sample.ground_dz

    def _probe_to_scene(self, p, a, dims=(PROBE_LENGTH, PROBE_RADIUS)):
        obj = CollisionObject(id=PROBE_ID)
        obj.header.frame_id = self.base_frame
        if p is None:
            obj.operation = CollisionObject.REMOVE
        else:
            obj.operation = CollisionObject.ADD
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = (float(v) for v in p)
            (pose.orientation.x, pose.orientation.y, pose.orientation.z,
             pose.orientation.w) = _quat_z_to(a)
            obj.primitives = [SolidPrimitive(type=SolidPrimitive.CYLINDER,
                                             dimensions=[float(v) for v in dims])]
            obj.primitive_poses = [pose]
        scene = PlanningScene(is_diff=True)
        scene.world.collision_objects = [obj]
        self._scene_pub.publish(scene)
        self._has_probe = p is not None

    def scan(self, x, y, dz):
        if self._has_probe:
            self._probe_to_scene(None, None)
        if not self._holding:
            self._gripper(GRIPPER_OPEN)

        def solve():
            T = self.base_pose_fn()
            if T is None:
                return None
            z = T[2, 3] + dz
            target, _ = self._to_base(np.array([x, y, z + self.target_height]))
            ground, _ = self._to_base(np.array([x, y, z]))
            if target is None or ground is None:
                return None
            if self.probe_object:
                r, h = SCAN_OBSTACLE
                self._probe_to_scene(ground + np.array([0.0, 0.0, h / 2]),
                                     np.array([0.0, 0.0, 1.0]), dims=(h, r))
            return self._ik.look_at(target, self.scan_height, q0=self._q, ground_z=ground[2])
        self._start(solve, f'skan ({x:.2f}, {y:.2f}, dz {100 * dz:+.0f} cm)')

    def _gripper(self, opening, sec: float = 1.5):
        msg = JointTrajectory(joint_names=GRIPPER_JOINTS)
        msg.points.append(JointTrajectoryPoint(
            positions=[float(v) for v in np.broadcast_to(opening, 2)],
            time_from_start=Duration(seconds=sec).to_msg()))
        if not self._gripper_client.server_is_ready():
            self.node.get_logger().warn('gripper_controller niedostępny')
            return
        self._gripper_client.send_goal_async(FollowJointTrajectory.Goal(trajectory=msg))

    def reach_hint(self):
        return self._reach_hint

    def pregrasp_unreachable(self):
        return self._unreachable

    def solving(self):
        return self._solving

    def pregrasp(self, sample: SamplePose):
        self._release()
        self._gripper(GRIPPER_OPEN)
        self._reach_hint = None
        self._unreachable = False

        def solve():
            p, a, down = self._sample_to_base(sample)
            if p is None:
                return None
            if self._upright_grasp(p, a, down, sample) is not None:
                q = self._upright_pregrasp(p, a, down, sample)
                if q is None:
                    self._reach_hint = self._find_reach(p, a, down, sample)
                return q
            if self.probe_object:
                self._probe_to_scene(p, a)
            height = max(self.pregrasp_height,
                         (GROUND_PLANE_Z + 0.04 - p[2]) / max(-down[2], 0.5))
            self._pregrasp_ctx = (p, a, down, height, False, None)
            q = self._ik.pregrasp(p, a, height, down=down, q0=self._q)
            if q is None:
                self._reach_hint = self._find_reach(p, a, down, sample)
            return q
        self._start(solve, 'pozycja przed chwytem')

    def _upright_pregrasp(self, p, a, down, sample: SamplePose):
        for tip in UPRIGHT_TIPS:
            p_grip, top, _ = self._upright_grasp(p, a, down, sample, tip)
            if self._ik.pregrasp(p_grip, a, 0.0, down=down, q0=self._q,
                                 n_starts=QUICK_STARTS) is None:
                continue
            top_h = float(np.dot(top - p_grip, -down))
            for h_top in np.arange(top_h, UPRIGHT_MIN_EXPOSED - tip - 1e-9, -0.02):
                height = float(h_top) + UPRIGHT_CLEARANCE
                q = self._ik.pregrasp(p_grip, a, height, down=down, q0=self._q)
                if q is not None and self._ik.vertical_path(
                        p_grip, a, np.linspace(height, 0.0, GRASP_STEPS + 1)[1:], down,
                        q) is not None:
                    break
                q = None
            if q is None:
                continue
            ex = float(h_top) + tip
            if self.probe_object:
                self._probe_to_scene(p_grip - down * (ex / 2 - tip), a, dims=(ex, PROBE_RADIUS))
            self._pregrasp_ctx = (p_grip, a, down, height, True, tip)
            self.node.get_logger().info(
                f'chwyt: próbka wbita - palce {100 * height:.0f} cm nad punktem chwytu '
                f'({100 * tip:.1f} cm nad gruntem), opuszczenie do kontaktu')
            return q
        return None

    def _find_reach(self, p, a, down, sample: SamplePose):
        upright = self._upright_grasp(p, a, down, sample) is not None
        ok = []
        for dx in REACH_SHIFTS:
            ps = p - np.array([dx, 0.0, 0.0])
            if upright:
                pairs = [(self._upright_grasp(ps, a, down, sample, t)[0], 0.0,
                          UPRIGHT_MIN_EXPOSED - t + UPRIGHT_CLEARANCE) for t in UPRIGHT_TIPS]
            else:
                pairs = [(ps, -self.grasp_depth, max(self.pregrasp_height, 0.04))]
            for pg, lo, hi in pairs:
                if all(self._ik.pregrasp(pg, a, h, down=down, q0=self._q,
                                         n_starts=QUICK_STARTS) is not None for h in (lo, hi)):
                    ok.append((float(dx), float(np.hypot(pg[0] - ARM_ROOT_X, pg[1]))))
                    break
        if not ok:
            self.node.get_logger().warn('chwyt: pozycja przed chwytem nieosiągalna z żadnego '
                                        'przesunięcia łazika')
            self._unreachable = True
            return None
        step = REACH_SHIFTS[1] - REACH_SHIFTS[0]
        runs, cur = [], [ok[0]]
        for prev, nxt in zip(ok, ok[1:]):
            if nxt[0] - prev[0] > 1.5 * step:
                runs.append(cur)
                cur = []
            cur.append(nxt)
        runs.append(cur)
        run = min(runs, key=lambda rn: min(abs(dx) for dx, _ in rn))
        dx, r = run[len(run) // 2] if len(run) % 2 else (
            0.5 * (run[len(run) // 2 - 1][0] + run[len(run) // 2][0]),
            0.5 * (run[len(run) // 2 - 1][1] + run[len(run) // 2][1]))
        self.node.get_logger().info(
            f'chwyt: pozycja przed chwytem osiągalna po przesunięciu łazika o '
            f'{100 * run[0][0]:+.0f}..{100 * run[-1][0]:+.0f} cm - podpowiedź {r:.2f} m od '
            'podstawy ramienia')
        return r

    def grasp(self, sample: SamplePose):
        ctx = self._pregrasp_ctx

        def solve():
            if ctx is None:
                return None
            p, a, down, height, upright, tip = ctx
            q_pre = self._q.copy()
            bottom = 0.0 if upright else -self.grasp_depth
            heights = np.linspace(height, bottom, GRASP_STEPS + 1)[1:]
            targets = [p]
            ps, as_, ds = (self._sample_to_base(sample) if sample is not None
                           else (None,) * 3)
            if ps is not None and upright:
                up = self._upright_grasp(ps, as_, ds, sample, tip)
                ps = None if up is None else up[0]
            if ps is not None:
                targets.insert(0, ps)
            for target in targets:
                down_path = self._ik.vertical_path(target, a, heights, down, q_pre)
                if down_path is not None:
                    T = self.base_pose_fn()
                    tgt = None if T is None else (T @ np.r_[target, 1.0])[:3]
                    u = self._unguarded_xy
                    guard = upright and not (u is not None and tgt is not None and math.hypot(
                        tgt[0] - u[0], tgt[1] - u[1]) < GUARD_RETRY_RADIUS)
                    if upright and not guard:
                        self.node.get_logger().info(
                            'chwyt: ponowny po kontakcie - zejście do punktu chwytu bez czujnika')
                    return {'down': down_path, 'up': down_path[-2::-1] + [q_pre],
                            'guard': guard, 'target': tgt, 'tip': tip}
            rho = float(np.hypot(p[0] - ARM_ROOT_X, p[1]))
            beta = float(np.degrees(np.arctan2(p[1], p[0] - ARM_ROOT_X)))
            self.node.get_logger().warn(
                f'chwyt: brak IK pionowego odcinka - cel w base_link '
                f'({p[0]:.3f}, {p[1]:.3f}, {p[2]:+.3f}), ρ={rho:.3f} m, β={beta:.0f}°, '
                f'oś ({a[0]:+.2f}, {a[1]:+.2f}, {a[2]:+.2f}), prześwit {100 * height:.1f} cm')
            return None
        if self._has_probe:
            self._probe_to_scene(None, None)
        self._start(solve, GRASP)

    def _upright_grasp(self, p, a, down, sample: SamplePose, tip=UPRIGHT_TIP_ABOVE_GROUND):
        a = np.asarray(a, float)
        if abs(float(a @ down)) / max(np.linalg.norm(a), 1e-9) <= UPRIGHT_COS:
            return None
        up = -np.asarray(down, float)
        g = self._ground_h(sample)
        ground = p + up * (g - float(up @ p)) if g is not None else p - up * 0.05
        exposed = UPRIGHT_EXPOSED[1]
        top = ground + up * exposed
        return ground + up * tip, top, exposed

    def stow(self):
        self._gripper(GRIPPER_CLOSED)
        self._start(lambda: np.array(STOW_Q, float), STOW)

    def _escape_up(self, what=STOW):
        self._escaped = True
        self.node.get_logger().warn(f'{what}: start w kolizji - najpierw {ESCAPE}')

        def solve():
            q = self._q.copy()
            T = self._ik.tcp.fk(dict(zip(ARM_JOINTS, q)))
            d = np.array([0.0, 0.0, -1.0])
            tip = T[:3, 3] + T[:3, 2] * FINGERTIP_OFFSET
            a = np.cross(T[:3, 1], d)
            if np.linalg.norm(a) < 1e-3:
                a = np.array([1.0, 0.0, 0.0])
            return self._ik.vertical_path(tip, a, list(ESCAPE_HEIGHTS), d, q)
        self._start(solve, ESCAPE)

    def _send_escape(self, path, seq):
        if not self._traj.server_is_ready():
            self._st = Status.FAILED
            return
        traj = JointTrajectory(joint_names=ARM_JOINTS)
        for i, q in enumerate(path, 1):
            traj.points.append(JointTrajectoryPoint(
                positions=[float(v) for v in q],
                time_from_start=Duration(seconds=i * self.grasp_step_time).to_msg()))

        def done(fut):
            if seq != self._seq:
                return
            code = fut.result().result.error_code
            retry = self._retry
            self._retry = None
            if retry is None or retry[1] == STOW:
                self.node.get_logger().info(f'{ESCAPE}: manip_controller kod {code} - {STOW}')
                self.stow()
                return
            self.node.get_logger().info(f'{ESCAPE}: manip_controller kod {code} - '
                                        f'ponowienie: {retry[1]}')
            self._start(*retry, escaped=True)

        def accepted(fut):
            h = fut.result()
            if seq != self._seq:
                return
            if not h.accepted:
                self._st = Status.FAILED
                return
            h.get_result_async().add_done_callback(done)
        self._traj.send_goal_async(FollowJointTrajectory.Goal(trajectory=traj)
                                   ).add_done_callback(accepted)

    def status(self) -> Status:
        return self._st

    def _start(self, solve, what, escaped=False):
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._ready_goal = None
        self._grasp = None
        self._st = Status.ACTIVE
        if what not in (STOW, ESCAPE) and not escaped:
            self._escaped = False
        if what != ESCAPE:
            self._last_move = (solve, what)
        if self._ik is None:
            self.node.get_logger().error('brak /robot_description - ramię niedostępne')
            self._st = Status.FAILED
            return
        self._solving = True

        def work():
            q = solve()
            with self._lock:
                if seq == self._seq:
                    self._ready_goal = (seq, q, what)
        threading.Thread(target=work, daemon=True).start()

    def tick(self):
        self.ticks += 1
        self._grasp_tick()
        with self._lock:
            goal, self._ready_goal = self._ready_goal, None
        if goal is None:
            return
        self._solving = False
        seq, q, what = goal
        if q is None:
            self.node.get_logger().warn(f'{what}: brak rozwiązania IK')
            self._st = Status.FAILED
            return
        if what == ESCAPE:
            self.node.get_logger().info(f'ramię: {ESCAPE}')
            self._send_escape(q, seq)
            return
        if what == GRASP:
            self._grasp = {'seq': seq, 'phase': 'down', 'up': q['up'], 't0': None,
                           'guard': q.get('guard', False), 'tilt0': self._tilt(),
                           'target': q.get('target'), 'tripped': False,
                           'tip': q.get('tip') or UPRIGHT_TIP_ABOVE_GROUND}
            self.node.get_logger().info('ramię: chwyt - opuszczenie')
            self._send_path(q['down'], seq)
            return
        if not self.client.server_is_ready():
            self.node.get_logger().warn('move_group niedostępny')
            self._st = Status.FAILED
            return
        g = MoveGroup.Goal()
        r = g.request
        r.group_name = self.group
        r.num_planning_attempts = 3
        r.allowed_planning_time = self.planning_time
        scaling = self.carry_scaling if self._holding else self.velocity_scaling
        r.max_velocity_scaling_factor = scaling
        r.max_acceleration_scaling_factor = scaling
        r.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=j, position=float(v), tolerance_above=JOINT_TOL,
                            tolerance_below=JOINT_TOL, weight=1.0)
            for j, v in zip(ARM_JOINTS, q)])]
        g.planning_options.plan_only = False
        g.planning_options.replan = True
        g.planning_options.replan_attempts = 2
        self.node.get_logger().info(f'ramię: {what}')
        self._goal_q = {seq: np.asarray(q, float)}
        fut = self.client.send_goal_async(g)
        fut.add_done_callback(lambda f: self._on_accepted(f, seq, what))

    def _on_accepted(self, fut, seq, what):
        h = fut.result()
        if seq != self._seq:
            return
        if not h.accepted:
            self.node.get_logger().warn(f'{what}: cel odrzucony przez move_group')
            self._st = Status.FAILED
            return
        h.get_result_async().add_done_callback(lambda f: self._on_result(f, seq, what))

    def _on_result(self, fut, seq, what):
        if seq != self._seq:
            return
        code = fut.result().result.error_code.val
        if code == MoveItErrorCodes.SUCCESS and self._holding and what == STOW:
            self._store()
        if code == MoveItErrorCodes.SUCCESS:
            self._st = Status.SUCCEEDED
            if what == STOW:
                self._escaped = False
        elif (code == MoveItErrorCodes.START_STATE_IN_COLLISION
              and not self._escaped and self._ik is not None):
            self._retry = self._last_move
            self._escape_up(what)
        else:
            self.node.get_logger().warn(f'{what}: move_group zwrócił kod {code}')
            self._st = Status.FAILED
            self._diagnose(seq, what)

    def _diagnose(self, seq, what):
        q = self._goal_q.get(seq)
        if q is None or self._joint_state is None or not self._validity.service_is_ready():
            return
        js = self._joint_state
        pos = dict(zip(js.name, js.position))
        pos.update({j: float(v) for j, v in zip(ARM_JOINTS, q)})
        rs = RobotState()
        rs.joint_state.name = list(pos)
        rs.joint_state.position = [float(v) for v in pos.values()]
        joints = ', '.join(f'{v:+.3f}' for v in q)
        lim = self._ik.lim
        at_limit = [f'{j} ({v:+.3f} ∈ [{lo:+.2f}, {hi:+.2f}])'
                    for j, v, (lo, hi) in zip(ARM_JOINTS, q, lim)
                    if min(v - lo, hi - v) < 2 * JOINT_TOL]

        def done(fut):
            r = fut.result()
            pairs = sorted({' / '.join(sorted((c.contact_body_1, c.contact_body_2)))
                            for c in r.contacts})
            limits = [c.constraint.joint_constraints[0].joint_name if
                      c.constraint.joint_constraints else '?'
                      for c in r.constraint_result if not c.result]
            self.node.get_logger().warn(
                f'{what}: cel {"poprawny" if r.valid else "NIEPOPRAWNY"} w scenie move_group '
                f'(stawy [{joints}]; kolizje: {", ".join(pairs) or "brak"}'
                f'{"; ograniczenia: " + ", ".join(limits) if limits else ""}'
                f'{"; przy limicie: " + ", ".join(at_limit) if at_limit else ""})')
        self._validity.call_async(GetStateValidity.Request(
            robot_state=rs, group_name=self.group)).add_done_callback(done)

    def _now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def _send_path(self, path, seq):
        if not self._traj.server_is_ready():
            self.node.get_logger().warn('manip_controller niedostępny')
            self._grasp_done(seq, False)
            return
        traj = JointTrajectory(joint_names=ARM_JOINTS)
        for i, q in enumerate(path, 1):
            traj.points.append(JointTrajectoryPoint(
                positions=[float(v) for v in q],
                time_from_start=Duration(seconds=i * self.grasp_step_time).to_msg()))
        fut = self._traj.send_goal_async(FollowJointTrajectory.Goal(trajectory=traj))
        fut.add_done_callback(lambda f: self._on_path_accepted(f, seq))

    def _on_path_accepted(self, fut, seq):
        h = fut.result()
        if seq != self._seq or self._grasp is None:
            return
        if not h.accepted:
            self.node.get_logger().warn('chwyt: trajektoria odrzucona przez manip_controller')
            self._grasp_done(seq, False)
            return
        self._path_handle = h
        h.get_result_async().add_done_callback(lambda f: self._on_path_result(f, seq))

    def _tilt(self):
        T = self.base_pose_fn()
        return None if T is None else T[:3, 2].copy()

    def _close_on_contact(self, g):
        z0, z = g.get('tilt0'), self._tilt()
        if z0 is None or z is None:
            return False
        tip, tgt = self._grip_point(), g.get('target')
        if tip is not None and tgt is not None and tip[2] - tgt[2] > UPRIGHT_EXPOSED[1] \
                - g['tip'] + GUARD_ABOVE_TIP:
            g['tilt0'] = z
            return False
        ang = float(np.degrees(np.arccos(np.clip(z0 @ z, -1.0, 1.0))))
        if ang < GUARD_TILT_DEG:
            return False
        h = getattr(self, '_path_handle', None)
        if h is not None:
            h.cancel_goal_async()
        self.node.get_logger().info(
            f'chwyt: kontakt z czubkiem (łazik przechylony o {ang:.1f}°) - zamykanie, '
            f'rozwarcie {np.round(self._jaws, 4).tolist()}')
        self._log_grip(g)
        self._gripper(GRIPPER_CLOSED)
        g['phase'], g['t0'], g['tripped'] = 'close', self._now(), True
        return True

    def _log_grip(self, g):
        tip, tgt = self._grip_point(), g.get('target')
        if tip is None or tgt is None:
            return
        d = tip - tgt
        self.node.get_logger().info(
            f'chwyt: palce ({tip[0]:.3f}, {tip[1]:.3f}, {tip[2]:.3f}), cel ({tgt[0]:.3f}, '
            f'{tgt[1]:.3f}, {tgt[2]:.3f}) w map, '
            f'odchyłka xy {100 * math.hypot(d[0], d[1]):.1f} cm')

    def _on_path_result(self, fut, seq):
        g = self._grasp
        if seq != self._seq or g is None:
            return
        code = fut.result().result.error_code
        if code != FollowJointTrajectory.Result.SUCCESSFUL:
            self.node.get_logger().warn(f'chwyt ({g["phase"]}): manip_controller kod {code}')
        if g['phase'] == 'down':
            self.node.get_logger().info(
                f'chwyt: na dole, rozwarcie {np.round(self._jaws, 4).tolist()} - zamykanie')
            self._log_grip(g)
            self._gripper(GRIPPER_CLOSED)
            g['phase'], g['t0'] = 'close', self._now()
        elif g['phase'] == 'up':
            held = self._jaws_hold()
            tgt = g.get('target')
            if held:
                self._unguarded_xy = None
            elif g.get('tripped') and tgt is not None:
                self._unguarded_xy = (float(tgt[0]), float(tgt[1]))
            self.node.get_logger().info(
                f'chwyt: rozwarcie szczęk {np.round(self._jaws, 4).tolist()} - '
                f'{"próbka w chwytaku" if held else "brak próbki"}')
            self._grasp_done(seq, held)

    def _grasp_tick(self):
        g = self._grasp
        if g is None:
            return
        if g['phase'] == 'down' and g.get('guard') and self._close_on_contact(g):
            return
        if g['phase'] == 'close' and self._now() - g['t0'] >= CLOSE_TIME:
            if self._jaws_hold():
                self._gripper(np.maximum(self._jaws - HOLD_SQUEEZE, GRIPPER_CLOSED), sec=0.5)
                self._attach_ack = None
                tip = self._grip_point(GRIP_POINT_DEPTH)
                if tip is not None:
                    self._publish_point(self._grasped_pub, tip)
                    self._sim_held = True
                    g['phase'], g['t0'] = 'attach', self._now()
                    self.node.get_logger().info(
                        f'chwyt: szczęki na próbce, rozwarcie {np.round(self._jaws, 4).tolist()}'
                        ' - przytrzymane, czekam na spaw')
                    return
            self._lift(g)
        elif g['phase'] == 'attach' and (self._attach_ack is not None
                                         or self._now() - g['t0'] >= ATTACH_TIMEOUT):
            self.node.get_logger().info(
                f'chwyt: spaw {"potwierdzony" if self._attach_ack else "niepotwierdzony"}')
            self._lift(g)

    def _lift(self, g):
        g['phase'] = 'up'
        self.node.get_logger().info(
            f'chwyt: zamknięty, rozwarcie {np.round(self._jaws, 4).tolist()} - podniesienie')
        self._send_path(g['up'], g['seq'])

    def _on_attached(self, msg):
        self._attach_ack = bool(msg.data)

    def _jaws_hold(self) -> bool:
        return bool(HOLD_GAP[0] < float(np.sum(self._jaws)) < HOLD_GAP[1])

    def _grasp_done(self, seq, held):
        if seq != self._seq:
            return
        self._grasp = None
        self._holding = held
        if held:
            self._attach_probe(True)
        else:
            self._release()
        self._st = Status.SUCCEEDED if held else Status.FAILED

    def _release(self):
        if self._holding:
            self._holding = False
            self._attach_probe(False)
        if self._sim_held:
            self._sim_held = False
            tip = self._grip_point()
            if tip is not None:
                self._publish_point(self._released_pub, tip)

    def _attach_probe(self, attach):
        aco = AttachedCollisionObject(link_name='tcp_connector', touch_links=TOUCH_LINKS)
        aco.object.id = PROBE_ID
        aco.object.header.frame_id = 'tcp_connector'
        scene = PlanningScene(is_diff=True)
        scene.robot_state.is_diff = True
        if attach:
            aco.object.operation = CollisionObject.ADD
            pose = Pose()
            pose.position.z = FINGERTIP_OFFSET - self.grasp_depth
            pose.orientation.y = pose.orientation.w = 0.5 ** 0.5
            aco.object.primitives = [SolidPrimitive(type=SolidPrimitive.CYLINDER,
                                                    dimensions=[PROBE_LENGTH, PROBE_RADIUS])]
            aco.object.primitive_poses = [pose]
        else:
            aco.object.operation = CollisionObject.REMOVE
            gone = CollisionObject(id=PROBE_ID, operation=CollisionObject.REMOVE)
            gone.header.frame_id = self.base_frame
            scene.world.collision_objects = [gone]
        scene.robot_state.attached_collision_objects = [aco]
        self._scene_pub.publish(scene)

    def _grip_point(self, depth=0.0):
        T = self.base_pose_fn()
        if T is None or self._ik is None:
            return None
        tcp = self._ik.tcp.fk(dict(zip(ARM_JOINTS, self._q)))
        return (T @ np.r_[tcp[:3, 3] + tcp[:3, 2] * (FINGERTIP_OFFSET - depth), 1.0])[:3]

    def _publish_point(self, pub, p):
        msg = PointStamped()
        msg.header.frame_id = self.map_frame
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.point.x, msg.point.y, msg.point.z = (float(v) for v in p)
        pub.publish(msg)

    def _store(self):
        self._holding = False
        self._sim_held = False
        self._attach_probe(False)
        tip = self._grip_point()
        if tip is None:
            return
        self._publish_point(self._stored_pub, tip)
        self.node.get_logger().info(
            f'próbka zebrana (chwytak w ({tip[0]:.2f}, {tip[1]:.2f}, {tip[2]:.2f}))')
