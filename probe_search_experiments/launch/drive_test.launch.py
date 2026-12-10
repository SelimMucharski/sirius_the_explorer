import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def _include(package, launch_file, arguments):
    path = os.path.join(get_package_share_directory(package), 'launch', launch_file)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                    launch_arguments=arguments.items())


def _variant(prefix, suffix):
    L = LaunchConfiguration
    return PythonExpression(["'", prefix, "' + '", L('yard'), "' + '_' + '", L('level'),
                             "' + '", suffix, "'"])


def _centered_params(context):
    import yaml
    src = os.path.join(get_package_share_directory('sirius_navigation'), 'config',
                       'nav2_params.yaml')
    centered = LaunchConfiguration('centered_paths').perform(context) == 'true'
    geometric = LaunchConfiguration('camera_obstacles').perform(context) != 'true'
    nav2_set = LaunchConfiguration('nav2_set').perform(context).strip()
    if not centered and not geometric and not nav2_set:
        context.launch_configurations['test_nav2_params'] = src
        return []
    with open(src) as f:
        data = yaml.safe_load(f)
    gc = data['global_costmap']['global_costmap']['ros__parameters']
    lc = data['local_costmap']['local_costmap']['ros__parameters']
    if centered:
        gc['inflation_layer']['cost_scaling_factor'] = 1.0
        gc['inflation_layer']['inflation_radius'] = 1.2
    if geometric:
        for c in (gc, lc):
            c['plugins'] = [q for q in c['plugins'] if q != 'obstacle_layer']
        lc['plugins'] = ['static_layer'] + lc['plugins']
        lc['static_layer'] = {'plugin': 'nav2_costmap_2d::StaticLayer',
                              'map_subscribe_transient_local': True}
        data['controller_server']['ros__parameters']['FollowPath'][
            'use_collision_detection'] = False
    for item in filter(None, (t.strip() for t in nav2_set.split(';'))):
        key, value = item.split('=', 1)
        node = data
        *path, last = key.split('.')
        for k in path:
            node = node.setdefault(k, {})
        node[last] = yaml.safe_load(value)
    out = tempfile.NamedTemporaryFile('w', prefix='nav2_drive_test_', suffix='.yaml',
                                      delete=False)
    yaml.safe_dump(data, out)
    out.close()
    context.launch_configurations['test_nav2_params'] = out.name
    return []


def generate_launch_description():
    L = LaunchConfiguration
    gazebo = get_package_share_directory('sirius_gazebo')
    maps = os.path.join(get_package_share_directory('probe_search'), 'config', 'maps')
    world_name = L('yard')
    sim = _include('sirius_gazebo', 'sirius_sim.launch.py', {
        'world': _variant(os.path.join(gazebo, 'worlds', ''), '.sdf'),
        'manipulator': 'none', 'nav2': 'false', 'rviz': 'false', 'teleop': 'false',
        'headless': L('headless'), 'localization': 'ground_truth', 'clock_rate': L('clock_rate'),
        'x': L('x'), 'y': L('y'), 'z': L('z'), 'yaw': L('yaw')})
    navigation = _include('probe_search', 'navigation.launch.py', {
        'use_sim_time': 'true', 'nav2_params_file': L('test_nav2_params'),
        'map': _variant(os.path.join(maps, ''), PythonExpression([
            "'_known_traversability.yaml' if '", L('known_obstacles'),
            "' == 'true' else '_traversability.yaml'"])),
        'terrain_heightmap': PythonExpression(["'", os.path.join(maps, ''), "' + '",
                                               L('yard'), "' + '_heightmap.yaml'"])})
    gt = Node(package='probe_search_experiments', executable='ground_truth_localization',
              parameters=[{'use_sim_time': True, 'world': world_name}], output='screen')
    test = Node(package='probe_search_experiments', executable='drive_test', output='screen',
                parameters=[{'use_sim_time': True, 'world': world_name,
                             'goals': L('goals'), 'labels': L('labels'),
                             'goal_timeout': L('goal_timeout'), 'output': L('output'),
                             'run': L('run'), 'photo_dir': L('photo_dir')}])
    return LaunchDescription([
        DeclareLaunchArgument('yard', default_value='erc2025',
                              choices=['erc2025', 'erc2026', 'square']),
        DeclareLaunchArgument('level', default_value='base', choices=['base', 'medium', 'dense']),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('z', default_value='0.05'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        DeclareLaunchArgument('centered_paths', default_value='true', choices=['true', 'false'],
                              description='łagodniejsza inflacja globalna (ścieżki środkiem '
                                          'korytarzy); false - parametry misji'),
        DeclareLaunchArgument('nav2_set', default_value='',
                              description="nadpisania parametrów Nav2 'a.b.c=v;...' "
                                          '(ścieżki w nav2_params.yaml, strojenie)'),
        DeclareLaunchArgument('camera_obstacles', default_value='true',
                              choices=['true', 'false'],
                              description='false - przeszkody tylko z mapy przejezdności '
                                          '(test geometrii świata z known_obstacles)'),
        DeclareLaunchArgument('known_obstacles', default_value='false',
                              choices=['true', 'false'],
                              description='mapa przejezdności z przeszkodami świata '
                                          '(passability.py '
                                          '--write-map): test fizycznej przejezdności'),
        DeclareLaunchArgument('goals', default_value='[5.0, 0.0]',
                              description='cele [x0, y0, x1, y1, ...] w ramce świata'),
        DeclareLaunchArgument('labels', default_value="['']"),
        DeclareLaunchArgument('goal_timeout', default_value='240.0'),
        DeclareLaunchArgument('output', default_value=''),
        DeclareLaunchArgument('run', default_value=''),
        DeclareLaunchArgument('photo_dir', default_value='',
                              description="klatki kamery przedniej z jazdy ('' - bez)"),
        DeclareLaunchArgument('headless', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('clock_rate', default_value='100'),
        OpaqueFunction(function=_centered_params),
        sim, navigation, gt,
        TimerAction(period=20.0, actions=[test]),
        RegisterEventHandler(OnProcessExit(target_action=test,
                                           on_exit=[EmitEvent(event=Shutdown())])),
    ])
