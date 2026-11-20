import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument,
                            IncludeLaunchDescription, RegisterEventHandler)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _spawner(controller, *extra_args, condition=None):
    return Node(
        package='controller_manager',
        executable='spawner',
        arguments=[controller,
                   '--controller-manager', '/controller_manager',
                   '--controller-manager-timeout', '60',
                   '--switch-timeout', '30',
                   *extra_args],
        output='screen',
        condition=condition,
    )


def generate_launch_description():
    gazebo_pkg = get_package_share_directory('sirius_gazebo')
    description_pkg = get_package_share_directory('sirius_description')
    
    try:
        probe_pkg = get_package_share_directory('probe_supervisor')
        probe_objects_path = os.path.dirname(probe_pkg)
    except Exception:
        probe_objects_path = None

    manipulator = LaunchConfiguration('manipulator')
    world = LaunchConfiguration('world')
    headless = LaunchConfiguration('headless')

    controllers_yaml = os.path.join(gazebo_pkg, 'config', 'controllers.yaml')
    robot_description = ParameterValue(
        Command([
            'xacro ', os.path.join(description_pkg, 'robots', 'sirius.urdf.xacro'),
            ' manipulator:=', manipulator,
            ' gazebo_controllers:=', controllers_yaml,
        ]),
        value_type=str,
    )

    resource_path_description = AppendEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH', os.path.dirname(description_pkg))
    resource_path_models = AppendEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH', os.path.join(gazebo_pkg, 'models'))

    resource_path_probe = AppendEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH', probe_pkg) if probe_pkg else None

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
        launch_arguments={
            'gz_args': [
                '-r -v 2 ',
                PythonExpression(["'-s --headless-rendering ' if '", headless,
                                  "' == 'true' else ''"]),
                world,
            ],
            'on_exit_shutdown': 'true',
        }.items(),
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
        output='screen',
    )

    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-topic', 'robot_description',
            '-name', 'sirius',
            '-x', LaunchConfiguration('x'),
            '-y', LaunchConfiguration('y'),
            '-z', LaunchConfiguration('z'),
            '-Y', LaunchConfiguration('yaw'),
        ],
        output='screen',
    )

    throttle_clock = PythonExpression(["float('", LaunchConfiguration('clock_rate'), "') > 0"])
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{
            'config_file': os.path.join(gazebo_pkg, 'config', 'gz_bridge.yaml'),
            'use_sim_time': True,
        }],
        output='screen',
        condition=UnlessCondition(throttle_clock),
    )
    bridge_raw_clock = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{
            'config_file': os.path.join(gazebo_pkg, 'config', 'gz_bridge.yaml'),
            'use_sim_time': True,
        }],
        remappings=[('/clock', '/clock_raw')],
        output='screen',
        condition=IfCondition(throttle_clock),
    )
    front_points = Node(
        package='depth_image_proc', executable='point_cloud_xyz_node', name='front_points',
        remappings=[('image_rect', '/front/depth/image_raw'),
                    ('camera_info', '/front/depth/camera_info'),
                    ('points', '/front/points')],
        parameters=[{'use_sim_time': True}],
        output='log',
    )
    clock_throttle = Node(
        package='topic_tools', executable='throttle', name='clock_throttle',
        arguments=['messages', '/clock_raw', LaunchConfiguration('clock_rate'), '/clock'],
        parameters=[{'use_sim_time': False}],
        output='screen',
        condition=IfCondition(throttle_clock),
    )

    spawn_joint_state_broadcaster = _spawner('joint_state_broadcaster')

    spawn_base_controller = _spawner(
        'sirius_base_controller',
        '--controller-ros-args', '-r ~/cmd_vel:=/cmd_vel -r ~/odom:=/odometry/wheels')

    with_arm = IfCondition(PythonExpression(["'", manipulator, "' != 'none'"]))
    spawn_manip_controller = _spawner('manip_controller', condition=with_arm)
    spawn_gripper_controller = _spawner('gripper_controller', condition=with_arm)

    spawn_controllers_after_robot = RegisterEventHandler(OnProcessExit(
        target_action=spawn_robot,
        on_exit=[spawn_joint_state_broadcaster, spawn_base_controller, spawn_manip_controller,
                 spawn_gripper_controller],
    ))

    launch_actions = [
        DeclareLaunchArgument('manipulator', default_value='none',
                              choices=['none', '6DOF'],
                              description='Which manipulator variant is simulated'),
        DeclareLaunchArgument('world',
                              default_value=os.path.join(gazebo_pkg, 'worlds', 'empty.sdf'),
                              description='Path to the SDF world'),
        DeclareLaunchArgument('headless', default_value='false', choices=['true', 'false'],
                              description='Run the Gazebo server without the GUI'),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('z', default_value='0.05'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        DeclareLaunchArgument('clock_rate', default_value='0',
                              description='/clock rate limit [Hz]; 0 - every physics step'),
        resource_path_description,
        resource_path_models,
    ]

    if resource_path_probe:
        launch_actions.append(resource_path_probe)

    launch_actions.extend([
        gz_sim,
        robot_state_publisher,
        spawn_robot,
        bridge,
        bridge_raw_clock,
        clock_throttle,
        front_points,
        spawn_controllers_after_robot,
    ])

    return LaunchDescription(launch_actions)
