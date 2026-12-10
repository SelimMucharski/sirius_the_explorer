import json
import math
import time

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Path
from probe_detector.infrastructure.gz_world_poses import GzWorldPoses
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile
from sensor_msgs.msg import Image


class DriveTest(Node):
    def __init__(self):
        super().__init__('drive_test')
        self.declare_parameter('world', 'erc2025')
        self.declare_parameter('goals', [0.0])
        self.declare_parameter('labels', [''])
        self.declare_parameter('goal_timeout', 240.0)
        self.declare_parameter('tolerance', 0.6)
        self.declare_parameter('output', '')
        self.declare_parameter('run', '')
        self.declare_parameter('nav2_timeout', 180.0)
        self.declare_parameter('photo_dir', '')
        self.declare_parameter('photo_period', 20.0)

        def p(n):
            return self.get_parameter(n).value
        g = list(p('goals'))
        self.goals = [(g[i], g[i + 1]) for i in range(0, len(g) - 1, 2)]
        labels = list(p('labels'))
        self.labels = labels if len(labels) == len(self.goals) else \
            [f'g{i}' for i in range(len(self.goals))]
        self.gt = GzWorldPoses(p('world'), 'sirius', probe_prefix='probe_object_', rate=10)
        self.client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.done = False
        self.image = None
        self.costmap = self.plan = None
        if p('photo_dir'):
            self.create_subscription(Image, '/front/color/image_raw', self._image,
                                     qos_profile_sensor_data)
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(OccupancyGrid, '/global_costmap/costmap',
                                     lambda m: setattr(self, 'costmap', m), latched)
            self.create_subscription(Path, '/plan', lambda m: setattr(self, 'plan', m), 10)

    def _image(self, msg):
        self.image = msg

    def photo(self, tag):
        import os
        import numpy as np
        from PIL import Image as PILImage
        d = self.get_parameter('photo_dir').value
        m = self.image
        if not d or m is None or m.encoding not in ('rgb8', 'bgr8'):
            return ''
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        if m.encoding == 'bgr8':
            a = a[..., ::-1]
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{self.get_parameter('run').value}_{tag}.jpg")
        PILImage.fromarray(a).save(path, quality=85)
        self.snapshot(path[:-4] + '.npz')
        return path

    def snapshot(self, path):
        import numpy as np
        c = self.costmap
        if c is None:
            return
        i = c.info
        plan = np.array([[q.pose.position.x, q.pose.position.y] for q in self.plan.poses]) \
            if self.plan is not None and self.plan.poses else np.empty((0, 2))
        q = self.pose() or (np.nan, np.nan)
        np.savez_compressed(path, cost=np.array(c.data, np.int8).reshape(i.height, i.width),
                            res=i.resolution, origin=[i.origin.position.x, i.origin.position.y],
                            plan=plan, robot=np.array(q), stamp=self.now())

    def pose(self):
        T = self.gt.robot_latest()
        return None if T is None else (float(T[0, 3]), float(T[1, 3]))

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def spin_for(self, wall):
        t = time.monotonic() + wall
        while rclpy.ok() and time.monotonic() < t:
            rclpy.spin_once(self, timeout_sec=0.05)

    def run(self):
        def p(n):
            return self.get_parameter(n).value
        t0 = time.monotonic()
        while not self.client.wait_for_server(timeout_sec=1.0):
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.monotonic() - t0 > p('nav2_timeout'):
                self.write({'error': 'Nav2 nieaktywny'})
                return
        self.spin_for(5.0)
        for (x, y), label in zip(self.goals, self.labels):
            self.write(self.drive(x, y, label))

    def drive(self, x, y, label):
        def p(n):
            return self.get_parameter(n).value
        start = self.pose()
        while start is None and rclpy.ok():
            self.spin_for(0.2)
            start = self.pose()
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
        yaw = math.atan2(y - start[1], x - start[0])
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), \
            math.cos(yaw / 2)
        t_start, last, path = self.now(), start, 0.0
        self.track = [start]
        photos, t_photo = [self.photo(f'{label}_0')], self.now()
        fut = self.client.send_goal_async(goal)
        while rclpy.ok() and not fut.done():
            self.spin_for(0.1)
        handle = fut.result()
        if handle is None or not handle.accepted:
            return self.result(label, x, y, start, 'odrzucony', t_start, path)
        res = handle.get_result_async()
        status = 'timeout'
        while rclpy.ok():
            self.spin_for(0.2)
            q = self.pose()
            if q is not None:
                path += math.dist(q, last)
                if math.dist(q, self.track[-1]) >= 0.1:
                    self.track.append(q)
                last = q
            if self.now() - t_photo >= p('photo_period'):
                photos.append(self.photo(f'{label}_{len(photos)}'))
                t_photo = self.now()
            if res.done():
                status = {GoalStatus.STATUS_SUCCEEDED: 'succeeded',
                          GoalStatus.STATUS_ABORTED: 'aborted',
                          GoalStatus.STATUS_CANCELED: 'canceled'}.get(res.result().status,
                                                                      str(res.result().status))
                break
            if self.now() - t_start > p('goal_timeout'):
                handle.cancel_goal_async()
                self.spin_for(2.0)
                break
        photos.append(self.photo(f'{label}_end'))
        row = self.result(label, x, y, start, status, t_start, path)
        row['track'] = [[round(a, 2), round(b, 2)] for a, b in self.track]
        row['photos'] = [f for f in photos if f]
        return row

    def result(self, label, x, y, start, status, t_start, path):
        def p(n):
            return self.get_parameter(n).value
        end = self.pose() or start
        dist = math.dist(end, (x, y))
        return {'run': p('run'), 'goal': label, 'x': x, 'y': y, 'start': start, 'end': end,
                'status': status, 'final_dist': round(dist, 3),
                'reached': dist <= p('tolerance'), 'sim_time': round(self.now() - t_start, 1),
                'path': round(path, 2), 'straight': round(math.dist(start, (x, y)), 2)}

    def write(self, row):
        self.get_logger().info(json.dumps(row, ensure_ascii=False))
        out = self.get_parameter('output').value
        if out:
            with open(out, 'a') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')


def main(args=None):
    rclpy.init(args=args)
    node = DriveTest()
    try:
        node.run()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
