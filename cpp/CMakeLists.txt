cmake_minimum_required(VERSION 3.20)
project(Tracker LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Add packages
find_package(OpenCV REQUIRED)
find_package(motcpp REQUIRED)

# Add source files
add_executable(tracker src/main.cpp src/BallDetector.cpp)

# Link libraries
target_include_directories(tracker PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(tracker PRIVATE ${OpenCV_LIBS})
target_link_libraries(tracker PRIVATE motcpp::motcpp)

# Include directories
target_include_directories(tracker PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
