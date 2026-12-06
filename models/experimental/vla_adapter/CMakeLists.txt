cmake_minimum_required(VERSION 3.20)

project(demo-vla_adapter)

# demo-vla_adapter — turns two camera views, a task and the robot's state into one action chunk
add_executable(${PROJECT_NAME}
    demo.cpp
)

# test-vla_adapter — the whole network with random weights against the official classes
# (random-net-reference.py writes the checkpoint and the references)
add_executable(test-vla_adapter
    random-net-test.cpp
)

# processing.h reproduces TF's crop_and_resize bit for bit, which a fused multiply-add
# breaks. Its pragmas turn contraction off for Clang and MSVC; GCC (fast by default)
# gets the flag as well, since its optimize pragma is not dependable.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(${PROJECT_NAME} PRIVATE -ffp-contract=off)
endif()

# The peak working set (GetProcessMemoryInfo)
if(WIN32)
    target_link_libraries(${PROJECT_NAME} psapi)
endif()
