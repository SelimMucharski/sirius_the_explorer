import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            SetLaunchConfiguration, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def _variant(prefix, suffix):
    return PythonExpression(["'", prefix, "' + '", LaunchConfiguration('yard'), "' + '_' + '",
                             LaunchConfiguration('level'), "' + '", suffix, "'"])


def _by_yard(erc2025, erc2026, square):
    return PythonExpression(["{'erc2025': '", erc2025, "', 'erc2026': '", erc2026,
                             "', 'square': '", square, "'}['", LaunchConfiguration('yard'),
                             "']"])


def _include(package, launch_file, arguments):
    path = os.path.join(get_package_share_directory(package), 'launch', launch_file)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                    launch_arguments=arguments.items())


def generate_launch_description():
    gazebo = get_package_share_directory('sirius_gazebo')
    L = LaunchConfiguration
    yard_heightmap = PythonExpression([
        "'", os.path.join(get_package_share_directory('probe_search'), 'config', 'maps', ''),
        "' + '", L('yard'), "' + '_heightmap.yaml'"])
    sim = _include('sirius_gazebo', 'sirius_sim.launch.py', {
        'world': L('world'), 'manipulator': '6DOF',
        'nav2': 'false', 'moveit': 'true', 'rviz': 'false', 'servo': 'false',
        'octomap': L('octomap'),
        'headless': L('headless'),
        'x': L('x'), 'y': L('y'), 'z': L('z'), 'yaw': L('yaw'),
        'localization': L('localization'),
        'clock_rate': L('clock_rate')})
    spawner = Node(package='probe_supervisor', executable='spawner', output='screen',
                   parameters=[{'use_sim_time': True, 'random_seed': L('seed'),
                                'area_min_x': L('area_min_x'), 'area_max_x': L('area_max_x'),
                                'area_min_y': L('area_min_y'), 'area_max_y': L('area_max_y'),
                                'spawn_z': 1.5, 'min_separation': 1.0,
                                'keep_out_x': L('x'), 'keep_out_y': L('y'),
                                'keep_out_radius': 2.0,
                                'traversability_map': L('traversability_map'),
                                'map_clearance': 0.5,
                                'spawn_map': L('spawn_map'),
                                'upright_fraction': L('upright_fraction'),
                                'heightmap': yard_heightmap,
                                'upright_keep_out': L('upright_keep_out'),
                                'track_poses': PythonExpression(
                                    ["'", L('headless'), "' == 'false'"])}])
    spawn = ExecuteProcess(cmd=['ros2', 'service', 'call', '/spawn_random_probes',
                                'probe_supervisor_interfaces/srv/SpawnRandomProbes',
                                ['{count: ', L('count'), '}']], output='screen')
    navigation = _include('probe_search', 'navigation.launch.py', {
        'use_sim_time': 'true', 'map': L('traversability_map'),
        'terrain_heightmap': L('terrain_heightmap'),
        'collision_horizon': L('collision_horizon')})
    gt_localization = Node(
        package='probe_search_experiments', executable='ground_truth_localization',
        parameters=[{'use_sim_time': True, 'world': L('gz_world')}], output='screen',
        condition=IfCondition(PythonExpression(
            ["'", L('localization'), "' == 'ground_truth'"])))
    rviz = Node(package='rviz2', executable='rviz2', name='rviz2_probe_search', output='log',
                arguments=['-d', os.path.join(get_package_share_directory('probe_search'),
                                              'config', 'probe_search.rviz')],
                parameters=[{'use_sim_time': True}],
                condition=IfCondition(L('probe_search_rviz')))
    watch = Node(package='probe_search_experiments', executable='probe_watch', output='screen',
                 parameters=[{'use_sim_time': True, 'output': L('watch_output'),
                              'seed': L('seed'), 'variant': L('variant'),
                              'world': L('gz_world')}],
                 condition=IfCondition(PythonExpression(["'", L('watch_output'), "' != ''"])))
    store = Node(package='probe_search_experiments', executable='sample_store', output='screen',
                 parameters=[{'use_sim_time': True, 'world': L('gz_world')}])
    bt_viewer = ExecuteProcess(cmd=['py-trees-tree-viewer'], output='log',
                               condition=IfCondition(L('bt_viewer')))
    search = _include('probe_search', 'probe_search.launch.py', {
        'strategy': L('strategy'), 'use_wrist': L('use_wrist'),
        'horizon_depth': L('horizon_depth'),
        'depth_occlusion': L('depth_occlusion'),
        'obstacle_occlusion': L('obstacle_occlusion'),
        'defer_cost': L('defer_cost'),
        'traversability_map': L('traversability_map'),
        'heightmap': yard_heightmap,
        'detector_config': L('detector_config'),
        'probe_object': L('octomap')})
    return LaunchDescription([
        DeclareLaunchArgument('seed', default_value='1'),
        DeclareLaunchArgument('yard', default_value='erc2025',
                              choices=['erc2025', 'erc2026', 'square'],
                              description='tor: ERC 2025, ERC 2026 (skan '
                                          'organizatorów) albo płaski plac 30 x 30 m'),
        DeclareLaunchArgument('level', default_value='base', choices=['base', 'medium', 'dense'],
                              description='gęstość kamieni: base - sam teren, medium - '
                                          'realistyczne kamienie, płyty i żwir, dense - medium + '
                                          'możliwie gęste, przejezdne pole kamieni do 0,6 m'),
        DeclareLaunchArgument('gz_world', default_value=L('yard'),
                              description='nazwa świata Gazebo (<world name>)'),
        DeclareLaunchArgument('x', default_value='0.0', description='start łazika [m]'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('z', default_value='0.05'),
        DeclareLaunchArgument('yaw', default_value=_by_yard('0.0', '1.5708', '0.0'),
                              description='kierunek startu [rad] (erc2026: S1 przodem do +y)'),
        DeclareLaunchArgument('world', default_value=_variant(
            os.path.join(gazebo, 'worlds', ''), '.sdf'),
                              description='Świat SDF (np. wariant z innym krokiem fizyki)'),
        DeclareLaunchArgument('count', default_value='3'),
        DeclareLaunchArgument('detector_config', default_value=os.path.join(
            get_package_share_directory('probe_search'), 'config', 'probe_detectors.yaml'),
                              description='Parametry probe_detector (np. inne wagi modeli)'),
        DeclareLaunchArgument('strategy', default_value='greedy',
                              choices=['greedy', 'horizon', 'meander', 'frontier', 'chase']),
        DeclareLaunchArgument('clock_rate', default_value='100',
                              description='/clock ograniczony do tylu Hz (sirius_gazebo; 0 - '
                                          'każdy krok fizyki, ~400 Hz: każdy węzeł rclpy '
                                          'z czasem symulacji zużywał 25-60% rdzenia)'),
        DeclareLaunchArgument('depth_occlusion', default_value='true',
                              choices=['true', 'false'],
                              description='przesłanianie przez kamienie z obrazu głębi klatki'),
        DeclareLaunchArgument('obstacle_occlusion', default_value='true',
                              choices=['true', 'false'],
                              description='przesłanianie V(q) póz przez przeszkody z kamery'),
        DeclareLaunchArgument('defer_cost', default_value='true', choices=['true', 'false'],
                              description='greedy: koszt odłożenia bliskiej obserwacji'),
        DeclareLaunchArgument('variant', default_value='',
                              description='etykieta wariantu do summary.json (analiza serii)'),
        DeclareLaunchArgument('collision_horizon', default_value='1.5',
                              description='Nav2 RPP: czas sprawdzania kolizji naprzód [s]'),
        DeclareLaunchArgument('horizon_depth', default_value='3',
                              description='horizon: liczba obserwacji w sekwencji (D)'),
        DeclareLaunchArgument('use_wrist', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('octomap', default_value='false', choices=['true', 'false'],
                              description='octomap w scenie MoveIt z kamery przedniej'),
        DeclareLaunchArgument('watch_output', default_value='',
                              description='katalog wyników obserwatora próbek ('' - wyłączony)'),
        DeclareLaunchArgument('headless', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('rviz', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('bt_viewer', default_value='false', choices=['true', 'false'],
                              description='podgląd drzewa zachowań misji (py_trees_ros_viewer)'),
        DeclareLaunchArgument('localization', default_value='ground_truth',
                              choices=['gnss', 'ground_truth', 'none'],
                              description='ground_truth = poza z Gazebo (D3, seria główna od '
                                          '2026-10-25); gnss = korekcja GNSS (wariant)'),
        DeclareLaunchArgument('traversability_map', default_value=_variant(os.path.join(
            get_package_share_directory('probe_search'), 'config', 'maps', ''),
            '_traversability.yaml'),
            description='mapa przejezdności: warstwa statyczna Nav2 i miejsca próbek '
                        "('' - bez niej)"),
        DeclareLaunchArgument('terrain_heightmap', default_value=PythonExpression([
            "'", os.path.join(get_package_share_directory('probe_search'), 'config', 'maps', ''),
            "' + '", L('yard'), "' + '_heightmap.yaml'"]),
            description="mapa wysokości terenu dla obstacle_cloud; '' - tylko lokalny grunt"),
        DeclareLaunchArgument('spawn_map', default_value=_variant(os.path.join(
            get_package_share_directory('probe_search'), 'config', 'maps', ''),
            '_spawn.yaml'),
            description='miejsca na próbki: bez miejsc, w których próbka znika w podłożu '
                        "(mesh kolizyjny niżej niż wizualny; '' - bez tego warunku)"),
        DeclareLaunchArgument('upright_fraction', default_value='0.0',
                              description='udział próbek wbitych pionowo w grunt (jak na ERC)'),
        DeclareLaunchArgument('upright_keep_out', default_value=PythonExpression([
            "('' if '", L('level'), "' == 'base' and '", L('yard'), "' != 'erc2026' else '",
            os.path.join(gazebo, 'models', ''), "' + '", L('yard'), "' + ('_rocks' if '",
            L('level'), "' == 'base' else '_dressing_' + '", L('level'),
            "') + '/footprints.yaml')"]),
            description='kamienie i płyty, w które nie wbija się pionowych próbek'),
        DeclareLaunchArgument('area_min_x', default_value=_by_yard('1.0', '-11.0', '-14.0')),
        DeclareLaunchArgument('area_max_x', default_value=_by_yard('20.0', '13.0', '14.0')),
        DeclareLaunchArgument('area_min_y', default_value=_by_yard('-10.0', '2.0', '-14.0')),
        DeclareLaunchArgument('area_max_y', default_value=_by_yard('8.0', '30.0', '14.0')),
        SetLaunchConfiguration('probe_search_rviz', L('rviz')),
        sim, navigation, spawner, gt_localization, rviz, watch, store,
        TimerAction(period=25.0, actions=[spawn]),
        TimerAction(period=40.0, actions=[search]),
        TimerAction(period=45.0, actions=[bt_viewer]),
    ])
