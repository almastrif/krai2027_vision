cmake_minimum_required(VERSION 3.10)
project(krai_vision_standalone)

set(CMAKE_CXX_STANDARD 17)
find_package(OpenCV REQUIRED)

set(ONNXRUNTIME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/onnxruntime")

include_directories(${OpenCV_INCLUDE_DIRS} "${ONNXRUNTIME_DIR}/include")
link_directories("${ONNXRUNTIME_DIR}/lib")

add_executable(vision_test main.cpp)
target_link_libraries(vision_test ${OpenCV_LIBS} onnxruntime)

set_target_properties(vision_test PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "${ONNXRUNTIME_DIR}/lib"
)
