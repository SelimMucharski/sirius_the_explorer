import math

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav2_msgs.action import NavigateThroughPoses
from probe_search.application.ports import Navigator, Status
from probe_search.infrastructure.ros_conversions import yaw_to_quat
from rclpy.action import ActionClient


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Nav2Navigator(Navigator):
    def __init__(self, node, pose_fn, map_frame='map', action='navigate_through_poses',
                 cmd_vel='/cmd_vel', xy_tol=0.05, yaw_tol=0.05, v_max=0.15, w_max=0.4,
                 fine_timeout=25.0, handover_distance=1.0, stall_time=8.0,
                 near_goal=0.6, near_yaw_tol=0.25, near_w=0.6):
        self.node = node
        self.pose_fn = pose_fn
        self.map_frame = map_frame
        self.client = ActionClient(node, NavigateThroughPoses, action)
        self.cmd_pub = node.create_publisher(TwistStamped, cmd_vel, 10)
        self.xy_tol, self.yaw_tol = xy_tol, yaw_tol
        self.v_max, self.w_max = v_max, w_max
        self.fine_timeout = fine_timeout
        self.handover_distance, self.stall_time = handover_distance, stall_time
        self.near_goal, self.near_w = near_goal, near_w
        self._near_tol = (near_goal, near_yaw_tol)
        self._tol = (xy_tol, yaw_tol)
        self._reach = None
        self._best = (float('inf'), 0.0)
        self._st = Status.IDLE
        self._seq = 0
        self._goal = None
        self._precise = False
        self._handle = None
        self._fine_t0 = None
        self._yaw_phase = False
        self._backup_until = None
        self._retrace = None
        self._turn = None
        self.ticks = 0

    def go_to(self, x, y, yaw, precise=False, via=(), reach=None):
        self._seq += 1
        seq = self._seq
        self._goal, self._precise, self._reach = (x, y, yaw), precise, reach
        self._fine_t0 = None
        self._tol = (self.xy_tol, self.yaw_tol)
        self._best = (float('inf'), self._now())
        self._st = Status.ACTIVE
        if not precise and reach is None:
            q = self.pose_fn()
            if q is not None and math.hypot(x - q[0], y - q[1]) < self.near_goal:
                if self._handle is not None:
                    self._seq += 1
                    self._handle.cancel_goal_async()
                    self._handle = None
                self._tol = self._near_tol
                self._fine_t0 = self._now()
                self._yaw_phase = True
                self.node.get_logger().info(
                    f'cel {math.hypot(x - q[0], y - q[1]):.2f} m od łazika - bez Nav2')
                return
        q = self.pose_fn() if reach is not None else None
        if q is not None and ((reach.stop_early and reach.contains(q)) or reach.direct):
            if self._handle is not None:
                self._handle.cancel_goal_async()
                self._handle = None
            if reach.stop_early and reach.contains(q):
                self._finish()
                return
            self._fine_t0 = self._now()
            self.node.get_logger().info('dojazd w zasięg bez Nav2')
            return
        if not self.client.server_is_ready():
            self.node.get_logger().warn('navigate_through_poses niedostępne',
                                        throttle_duration_sec=5.0)
            self._st = Status.FAILED
            return
        pts = list(via) + [(x, y)]
        poses = [self._pose(px, py, math.atan2(pts[i + 1][1] - py, pts[i + 1][0] - px))
                 for i, (px, py) in enumerate(pts[:-1])] + [self._pose(x, y, yaw)]
        fut = self.client.send_goal_async(NavigateThroughPoses.Goal(poses=poses))
        fut.add_done_callback(lambda f: self._on_accepted(f, seq))

    def _pose(self, x, y, yaw) -> PoseStamped:
        ps = PoseStamped()
        ps.header.frame_id = self.map_frame
        ps.header.stamp = self.node.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        (ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z,
         ps.pose.orientation.w) = yaw_to_quat(yaw)
        return ps

    def cancel(self):
        self._seq += 1
        if self._handle is not None:
            self._handle.cancel_goal_async()
            self._handle = None
        if (self._fine_t0 is not None or self._backup_until is not None
                or self._retrace is not None or self._turn is not None):
            self._stop()
        self._fine_t0 = None
        self._backup_until = None
        self._retrace = self._turn = None
        self._goal = None
        self._reach = None
        self._st = Status.IDLE

    def back_up(self, distance: float):
        self.cancel()
        self._backup_until = self._now() + distance / self.v_max
        self._st = Status.ACTIVE
        self.node.get_logger().warn(f'cofanie {distance:.1f} m (utknięcie)')

    def retrace(self, points):
        self.cancel()
        pts = [(float(x), float(y)) for x, y in points]
        q = self.pose_fn()
        if not pts or q is None:
            self.back_up(0.8)
            return
        path = sum(math.dist(a, b) for a, b in zip([q[:2]] + pts[:-1], pts))
        self._retrace = [pts, 0, self._now() + 2.0 * path / self.v_max + 15.0]
        self._st = Status.ACTIVE
        self.node.get_logger().warn(
            f'powrót po śladzie {path:.1f} m ({len(pts)} punktów, utknięcie)')

    def rotate(self, angle: float):
        self.cancel()
        q = self.pose_fn()
        if q is None:
            self._st = Status.SUCCEEDED
            return
        self._turn = (_wrap(q[2] + angle), self._now() + abs(angle) / (0.5 * self.near_w) + 10.0)
        self._st = Status.ACTIVE
        self.node.get_logger().warn(f'obrót w miejscu o {math.degrees(angle):.0f}° (utknięcie)')

    def status(self) -> Status:
        return self._st

    def _retrace_step(self):
        pts, i, t_end = self._retrace
        q = self.pose_fn()
        if q is None or self._now() > t_end:
            if q is not None:
                self.node.get_logger().warn('powrót po śladzie: limit czasu')
            self._retrace = None
            self._finish()
            return
        while i < len(pts) and math.dist(q[:2], pts[i]) < (0.15 if i == len(pts) - 1 else 0.3):
            i += 1
        self._retrace[1] = i
        if i == len(pts):
            self._retrace = None
            self._finish()
            return
        gx, gy = pts[i]
        heading = _wrap(math.atan2(gy - q[1], gx - q[0]) + math.pi)
        e = _wrap(heading - q[2])
        w = max(-self.w_max, min(self.w_max, 1.5 * e))
        self._send(0.0 if abs(e) > 0.35 else -self.v_max, w)

    def _turn_step(self):
        yaw, t_end = self._turn
        q = self.pose_fn()
        e = 0.0 if q is None else _wrap(yaw - q[2])
        if abs(e) <= 0.1 or self._now() > t_end:
            self._turn = None
            self._finish()
            return
        w = max(-self.near_w, min(self.near_w, 1.5 * e))
        self._send(0.0, w if abs(w) > 0.1 else math.copysign(0.1, e))

    def _on_accepted(self, fut, seq):
        if seq != self._seq:
            return
        handle = fut.result()
        if not handle.accepted:
            self.node.get_logger().warn('cel odrzucony przez Nav2')
            self._st = Status.FAILED
            return
        self._handle = handle
        handle.get_result_async().add_done_callback(lambda f: self._on_result(f, seq))

    def _on_result(self, fut, seq):
        status = fut.result().status
        self.node.get_logger().debug(f'Nav2 wynik {status} (cel #{seq}, bieżący #{self._seq})')
        if seq != self._seq:
            return
        self._handle = None
        if status != GoalStatus.STATUS_SUCCEEDED:
            self._st = Status.FAILED
        elif self._precise:
            self._fine_t0 = self._now()
            self._yaw_phase = False
            self.node.get_logger().info('Nav2 u celu - dokładny dojazd')
        else:
            self._st = Status.SUCCEEDED

    def _now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def _send(self, v, w):
        m = TwistStamped()
        m.header.frame_id = 'base_link'
        m.twist.linear.x, m.twist.angular.z = float(v), float(w)
        self.cmd_pub.publish(m)

    def _stop(self):
        self._send(0.0, 0.0)

    def _finish(self, ok_msg=None):
        self._stop()
        self._fine_t0 = None
        if ok_msg:
            self.node.get_logger().warn(ok_msg)
        self._st = Status.SUCCEEDED

    def _check_stall(self):
        if not self._precise or self._handle is None or self._goal is None:
            return
        q = self.pose_fn()
        if q is None:
            return
        d = math.hypot(self._goal[0] - q[0], self._goal[1] - q[1])
        now = self._now()
        if d < self._best[0] - 0.05:
            self._best = (d, now)
        elif d < self.handover_distance and now - self._best[1] > self.stall_time:
            self.node.get_logger().info(
                f'Nav2 bez postępu {d:.2f} m od celu - dokładny dojazd przejmuje')
            self._seq += 1
            self._handle.cancel_goal_async()
            self._handle = None
            self._fine_t0 = now
            self._yaw_phase = False

    def tick(self):
        self.ticks += 1
        if self._backup_until is not None:
            if self._now() < self._backup_until:
                self._send(-self.v_max, 0.0)
                return
            self._backup_until = None
            self._finish()
            return
        if self._retrace is not None:
            self._retrace_step()
            return
        if self._turn is not None:
            self._turn_step()
            return
        self._check_stall()
        if (self._reach is not None and self._st == Status.ACTIVE
                and (self._reach.stop_early or self._fine_t0 is not None)):
            q = self.pose_fn()
            if q is not None and self._reach.contains(q):
                if self._handle is not None:
                    self._seq += 1
                    self._handle.cancel_goal_async()
                    self._handle = None
                r, b = self._reach.polar(q)
                self.node.get_logger().info(
                    f'próbka w zasięgu ramienia: {r:.2f} m, {math.degrees(b):.0f}° - stop')
                self._finish()
                return
        if self._fine_t0 is None or self._goal is None:
            return
        q = self.pose_fn()
        if q is None:
            return
        if self._reach is not None:
            self._reach_step(q)
            return
        gx, gy, gyaw = self._goal
        dx, dy = gx - q[0], gy - q[1]
        dist = math.hypot(dx, dy)
        self.node.get_logger().info(
            f'dokładny dojazd: {dist:.2f} m, kurs {math.degrees(_wrap(gyaw - q[2])):.0f}°',
            throttle_duration_sec=2.0)
        if self._now() - self._fine_t0 > self.fine_timeout:
            self._finish(f'dokładny dojazd: limit czasu, błąd {dist:.2f} m')
            return
        xy_tol, yaw_tol = self._tol
        near = self._tol == self._near_tol
        if self._yaw_phase and not near and dist > max(3 * xy_tol, 0.25):
            self._yaw_phase = False
        if not self._yaw_phase and dist <= xy_tol:
            self._yaw_phase = True
        if not self._yaw_phase:
            bearing = math.atan2(dy, dx)
            reverse = abs(_wrap(bearing - q[2])) > math.pi / 2 and dist < 0.5
            heading = _wrap(bearing + math.pi) if reverse else bearing
            e = _wrap(heading - q[2])
            if abs(e) > 0.1:
                self._send(0.0, max(-self.w_max, min(self.w_max, 1.5 * e)))
            else:
                v = max(0.04, min(self.v_max, 0.8 * dist)) * (-1.0 if reverse else 1.0)
                self._send(v, max(-self.w_max, min(self.w_max, 1.5 * e)))
            return
        e = _wrap(gyaw - q[2])
        if abs(e) > yaw_tol:
            w_lim = self.near_w if near else 0.5 * self.w_max
            w = max(-w_lim, min(w_lim, 1.5 * e))
            self._send(0.0, w if abs(w) > 0.08 else math.copysign(0.08, e))
            return
        self._finish()

    def _reach_step(self, q):
        rp = self._reach.params
        r, b = self._reach.polar(q)
        self.node.get_logger().info(
            f'dojazd w zasięg: {r:.2f} m od podstawy ramienia, {math.degrees(b):.0f}°',
            throttle_duration_sec=2.0)
        if self._now() - self._fine_t0 > self.fine_timeout:
            self._finish(f'dojazd w zasięg: limit czasu, {r:.2f} m, {math.degrees(b):.0f}°')
            return
        lo = self._reach.r_min + rp.reach_margin
        hi = self._reach.r_max - rp.reach_margin
        a_max = math.radians(rp.workspace_half_angle_deg - rp.reach_angle_margin_deg)
        limit = a_max if lo <= r <= hi else min(a_max, math.radians(45.0))
        if abs(b) > limit:
            e = b - math.copysign(0.8 * limit, b)
            w = max(-0.5 * self.w_max, min(0.5 * self.w_max, 1.5 * e))
            self._send(0.0, w if abs(w) > 0.08 else math.copysign(0.08, e))
            return
        mid = self._reach.mid
        v = 0.8 * (r - mid) / max(math.cos(b), 0.5)
        v = math.copysign(max(0.04, min(self.v_max, abs(v))), v)
        self._send(v, 0.0)
