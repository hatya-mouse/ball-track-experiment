cmake_minimum_required(VERSION 3.20)
project(Tracker LANGUAGES CXX)
include(FetchContent)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Add motcpp library
FetchContent_Declare(
    motcpp
    GIT_REPOSITORY https://github.com/Geekgineer/motcpp.git
    GIT_TAG        b35c1897b15ae8ea1bee3d91d31165b08550fe8a
)
FetchContent_MakeAvailable(motcpp)

# Add packages
find_package(OpenCV REQUIRED)
# find_package(motcpp REQUIRED)

# Add source files
add_executable(tracker src/main.cpp src/BallDetector.cpp src/Tracker.cpp src/utils.cpp)
add_executable(tracker_eval src/eval_main.cpp src/BallDetector.cpp src/Tracker.cpp src/utils.cpp)

# Link libraries
target_link_libraries(tracker PRIVATE ${OpenCV_LIBS})
target_link_libraries(tracker PRIVATE motcpp::motcpp)
target_link_libraries(tracker_eval PRIVATE ${OpenCV_LIBS})
target_link_libraries(tracker_eval PRIVATE motcpp::motcpp)

# Include directories
target_include_directories(tracker PRIVATE ${OpenCV_INCLUDE_DIRS})
target_include_directories(tracker PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(tracker_eval PRIVATE ${OpenCV_INCLUDE_DIRS})
target_include_directories(tracker_eval PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
