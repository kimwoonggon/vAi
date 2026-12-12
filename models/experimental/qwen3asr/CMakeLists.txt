cmake_minimum_required(VERSION 3.20)

project(demo-qwen3asr)

# demo-qwen3asr — transcribes a WAV file, streaming the text, and reports timings
add_executable(${PROJECT_NAME}
    demo.cpp
)
