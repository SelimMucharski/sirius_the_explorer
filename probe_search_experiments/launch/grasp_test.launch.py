import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription,
                            RegisterEventHandler, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _include(package, launch_file, arguments):
    path = os.path.join(get_package_share_directory(package), 'launch', launch_file)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                    launch_arguments=arguments.items())


def generate_launch_description():
    L = LaunchConfiguration
    gazebo = _include('sirius_gazebo', 'sirius_gazebo.launch.py', {
        'manipulator': '6DOF', 'headless': L('headless'), 'world': L('world'),
        'x': L('x'), 'y': L('y'), 'z': L('z'), 'yaw': L('yaw')})
    detectors = _include('probe_detector', 'probe_detectors.launch.py', {
        'config': os.path.join(get_package_share_directory('probe_search'), 'config',
                               'probe_detectors.yaml'),
        'use_sim_time': 'true', 'cameras': 'wrist'})
    store = Node(package='probe_search_experiments', executable='sample_store', output='screen',
                 parameters=[{'use_sim_time': True, 'world': L('world_name')}])
    moveit = _include('sirius_moveit_config', 'moveit.launch.py', {
        'use_sim_time': 'true', 'use_rviz': 'false', 'use_servo': 'false'})
    test = Node(package='probe_search_experiments', executable='grasp_test', output='screen',
                parameters=[{'use_sim_time': True, 'output': L('output'),
                             'world': L('world_name'),
                             'grasp_depth': L('grasp_depth'),
                             'carry_scaling': L('carry_scaling'),
                             'step_time': L('step_time'), 'offset': L('offset'),
                             'upright': L('upright'), 'perceive': L('perceive'),
                             'candidate_error': L('candidate_error'), 'bury': L('bury'),
                             'reach': L('reach'), 'lateral_deg': L('lateral_deg'),
                             'yaw_deg': L('yaw_deg'), 'seed': L('seed'),
                             'grasp_miss': L('grasp_miss'), 'rescan': L('rescan')}])
    return LaunchDescription([
        DeclareLaunchArgument('output'),
        DeclareLaunchArgument('headless', default_value='true'),
        DeclareLaunchArgument('world_name', default_value='empty'),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('z', default_value='0.05'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        DeclareLaunchArgument('grasp_depth', default_value='0.012'),
        DeclareLaunchArgument('carry_scaling', default_value='0.2'),
        DeclareLaunchArgument('step_time', default_value='1.2'),
        DeclareLaunchArgument('offset', default_value='0.0'),
        DeclareLaunchArgument('upright', default_value='false',
                              description='próbka wbita pionowo (statyczna)'),
        DeclareLaunchArgument('world', default_value=os.path.join(
            get_package_share_directory('sirius_gazebo'), 'worlds', 'empty.sdf')),
        DeclareLaunchArgument('perceive', default_value='false',
                              description='pozycja do chwytu z kamery nadgarstka'),
        DeclareLaunchArgument('candidate_error', default_value='0.1'),
        DeclareLaunchArgument('bury', default_value='0.35'),
        DeclareLaunchArgument('reach', default_value='[0.70]'),
        DeclareLaunchArgument('lateral_deg', default_value='[0.0, 30.0, -30.0]'),
        DeclareLaunchArgument('yaw_deg', default_value='[0.0, 45.0, 90.0]'),
        DeclareLaunchArgument('seed', default_value='0'),
        DeclareLaunchArgument('grasp_miss', default_value='0.0',
                              description='celowy błąd celu chwytu [m] (perceive)'),
        DeclareLaunchArgument('rescan', default_value='false',
                              description='ponowny skan po nieudanym chwycie (perceive)'),
        gazebo, moveit, detectors, store,
        TimerAction(period=20.0, actions=[test]),
        RegisterEventHandler(OnProcessExit(target_action=test,
                                           on_exit=[EmitEvent(event=Shutdown())])),
    ])
