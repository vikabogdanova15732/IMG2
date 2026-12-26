cmake_minimum_required(VERSION 3.16)

project(kurs_work LANGUAGES CXX)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)

add_executable(main
    src/main.cpp
    src/morphology.cpp
    src/components.cpp
    src/detection.cpp
)

target_compile_features(main PRIVATE cxx_std_17)

target_include_directories(main PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(main PRIVATE ${OpenCV_LIBS})