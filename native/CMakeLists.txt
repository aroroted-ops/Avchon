cmake_minimum_required(VERSION 3.16)
project(avchon_native VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(avchon_c STATIC
    src/c/common.c
    src/c/conditions.c
    src/c/dsp.c
    src/c/audio_analyzer.c
    src/c/touch_analyzer.c
    src/c/video_analyzer.c
)
target_include_directories(avchon_c PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
if(UNIX)
    target_link_libraries(avchon_c PUBLIC m)
endif()

add_library(avchon_cpp STATIC
    src/cpp/json.cpp
    src/cpp/random_forest.cpp
    src/cpp/fusion_engine.cpp
    src/cpp/neural_net.cpp
    src/cpp/http_server.cpp
)
target_include_directories(avchon_cpp PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(avchon_cpp PUBLIC
    avchon_c
    Threads::Threads
)
if(WIN32)
    target_link_libraries(avchon_cpp PUBLIC ws2_32)
endif()

if(MSVC)
    target_compile_options(avchon_c PRIVATE /W4 /D_CRT_SECURE_NO_WARNINGS)
    target_compile_options(avchon_cpp PRIVATE /W4 /D_CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(avchon_c PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(avchon_cpp PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(avchon_cli src/cpp/main_cli.cpp)
target_link_libraries(avchon_cli PRIVATE avchon_cpp)

add_executable(avchon_server src/cpp/main_server.cpp)
target_link_libraries(avchon_server PRIVATE avchon_cpp)

add_executable(avchon_backend_cli src/cpp/backend_cli.cpp)
target_link_libraries(avchon_backend_cli PRIVATE avchon_cpp)

enable_testing()
add_executable(avchon_tests tests/test_native.cpp)
target_link_libraries(avchon_tests PRIVATE avchon_cpp)
add_test(NAME avchon_unit_and_integration_tests COMMAND avchon_tests)
