cmake_minimum_required(VERSION 3.8)
project(sirius_navigation)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

install(PROGRAMS
  scripts/autonomy.py
  scripts/imu_align_north.py
  scripts/random_traversal.py
  scripts/simple_goal_relay.py
  scripts/obstacle_cloud.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_python_install_package(${PROJECT_NAME})

install(DIRECTORY
  config
  launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
