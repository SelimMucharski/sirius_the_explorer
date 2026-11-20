import math
import os
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def _include(package, launch_file, arguments, condition=None):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory(package), 'launch', launch_file)),
        launch_arguments=arguments.items(),
        condition=condition,
    )


def _world_datum(world_file):
    sc = ET.parse(world_file).getroot().find('world').find('spherical_coordinates')
    if sc is None:
        raise RuntimeError(
            f'{world_file}: no <spherical_coordinates> (needed by localization:=gnss)')
    def value(tag):
        return float(sc.findtext(tag, '0'))
    return [value('latitude_deg'), value('longitude_deg'), math.radians(value('heading_deg'))]


def generate_launch_description():
    gazebo_pkg = get_package_share_directory('sirius_gazebo')

    manipulator = LaunchConfiguration('manipulator')
    nav2 = LaunchConfiguration('nav2')
    rviz = LaunchConfiguration('rviz')

    with_moveit = IfCondition(PythonExpression([
        "'", LaunchConfiguration('moveit'), "' == 'true' and '", manipulator, "' != 'none'"]))

    gazebo = _include('sirius_gazebo', 'sirius_gazebo.launch.py', {
        'manipulator': manipulator,
        'world': LaunchConfiguration('world'),
        'headless': LaunchConfiguration('headless'),
        'x': LaunchConfiguration('x'),
        'y': LaunchConfiguration('y'),
        'z': LaunchConfiguration('z'),
        'yaw': LaunchConfiguration('yaw'),
    })

    ekf_odom = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_odom',
        parameters=[os.path.join(gazebo_pkg, 'config', 'ekf.yaml'), {'use_sim_time': True}],
        remappings=[('odometry/filtered', '/odometry/filtered')],
        output='screen',
    )

    no_gnss = IfCondition(PythonExpression(
        ["'", LaunchConfiguration('localization'), "' == 'none'"]))

    map_to_odom = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='map_to_odom',
        arguments=['--frame-id', 'map', '--child-frame-id', 'odom',
                   '--x', LaunchConfiguration('x'), '--y', LaunchConfiguration('y'),
                   '--yaw', LaunchConfiguration('yaw')],
        parameters=[{'use_sim_time': True}],
        condition=no_gnss,
    )

    def gnss_odom_correction(context):
        if LaunchConfiguration('localization').perform(context) != 'gnss':
            return []
        lat, lon, heading = _world_datum(LaunchConfiguration('world').perform(context))
        return [Node(
            package='sirius_navigation',
            executable='gnss_odom_correction.py',
            name='gnss_odom_correction',
            parameters=[{'use_sim_time': True, 'datum_latitude': lat, 'datum_longitude': lon,
                         'datum_heading': heading,
                         'odom_yaw': float(LaunchConfiguration('yaw').perform(context))}],
            output='screen',
        )]

    navigation = _include('sirius_navigation', 'nav2.launch.py', {
        'use_sim_time': 'true',
    }, condition=IfCondition(nav2))

    nav2_rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2_nav2',
        arguments=['-d', os.path.join(get_package_share_directory('nav2_bringup'),
                                      'rviz', 'nav2_default_view.rviz')],
        parameters=[{'use_sim_time': True}],
        output='screen',
        condition=IfCondition(PythonExpression(["'", nav2, "' == 'true' and '", rviz,
                                                "' == 'true'"])),
    )

    moveit = _include('sirius_moveit_config', 'moveit.launch.py', {
        'use_sim_time': 'true',
        'use_rviz': rviz,
        'use_servo': LaunchConfiguration('servo'),
        'octomap': LaunchConfiguration('octomap'),
    }, condition=with_moveit)

    teleop = _include('sirius_teleop', 'teleop.launch.py', {
        'use_sim_time': 'true',
    }, condition=IfCondition(LaunchConfiguration('teleop')))

    return LaunchDescription([
        DeclareLaunchArgument('manipulator', default_value='none',
                              choices=['none', '6DOF'],
                              description='Which manipulator variant is simulated'),
        DeclareLaunchArgument('world',
                              default_value=os.path.join(gazebo_pkg, 'worlds', 'erc2025.sdf'),
                              description='Path to the SDF world'),
        DeclareLaunchArgument('headless', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('nav2', default_value='true', choices=['true', 'false'],
                              description='Start Nav2'),
        DeclareLaunchArgument('moveit', default_value='true', choices=['true', 'false'],
                              description='Start MoveIt (ignored when manipulator:=none)'),
        DeclareLaunchArgument('rviz', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('servo', default_value='true', choices=['true', 'false'],
                              description='Start MoveIt Servo (gamepad jogging of the arm)'),
        DeclareLaunchArgument('octomap', default_value='false', choices=['true', 'false'],
                              description='MoveIt octomap from the front depth camera'),
        DeclareLaunchArgument('teleop', default_value='false', choices=['true', 'false'],
                              description='Start gamepad teleoperation (sirius_teleop)'),
        DeclareLaunchArgument('localization', default_value='gnss',
                              choices=['gnss', 'none', 'ground_truth'],
                              description='map->odom corrected by GNSS (gnss), static (none) '
                                          'or from the Gazebo pose (ground_truth)'),
        DeclareLaunchArgument('x', default_value='0.0',
                              description='Rover spawn position in the world frame [m]'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('z', default_value='0.05',
                              description='Spawn height: ground at (x, y) + ~0.05 m'),
        DeclareLaunchArgument('yaw', default_value='0.0',
                              description='Rover heading at spawn in the world frame [rad]'),
        gazebo,
        ekf_odom,
        map_to_odom,
        OpaqueFunction(function=gnss_odom_correction),
        navigation,
        nav2_rviz,
        moveit,
        teleop,
    ])
