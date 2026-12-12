cmake_minimum_required(VERSION 3.20)

project(demo-campplus)

# demo-campplus — CAM++ speaker embeddings for WAVs, their cosine scores, and --verify
add_executable(${PROJECT_NAME}
    demo.cpp
)
