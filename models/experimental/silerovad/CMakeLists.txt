cmake_minimum_required(VERSION 3.20)

project(demo-silerovad)

# demo-silerovad — speech probabilities, segments and per-frame timings for a WAV
add_executable(${PROJECT_NAME}
    demo.cpp
)
