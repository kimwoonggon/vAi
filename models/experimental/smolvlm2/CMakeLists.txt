cmake_minimum_required(VERSION 3.20)

project(demo-smolvlm2)

# demo-smolvlm2 — answers one prompt about one image and reports timings
add_executable(${PROJECT_NAME}
    demo.cpp
)
