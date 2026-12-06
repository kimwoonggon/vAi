cmake_minimum_required(VERSION 3.20)

project(demo-evo1)

# demo-evo1 - turns two camera views, a task and the robot's state into one action chunk
add_executable(${PROJECT_NAME}
    demo.cpp
)
if(WIN32)
    target_link_libraries(${PROJECT_NAME} PRIVATE psapi)   # GetProcessMemoryInfo (peak memory)
endif()

# test-evo1-blocks - block-level random-weight tests against PyTorch (tests/blocks.py makes the input)
add_executable(test-evo1-blocks
    tests/test-blocks.cpp
)
