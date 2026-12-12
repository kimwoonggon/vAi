cmake_minimum_required(VERSION 3.20)

project(demo-faceswap)

# demo-faceswap: SimSwap 224 (netArc identity + generator) on vAi, with --verify
add_executable(${PROJECT_NAME} demo.cpp)

# test-faceswap-processing: alignment, warps, masks and the multi-face composite
add_executable(test-faceswap-processing processing-test.cpp)
