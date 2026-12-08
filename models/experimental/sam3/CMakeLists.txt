cmake_minimum_required(VERSION 3.20)

project(demo-sam3)

# demo-sam3 — text-prompted instance segmentation of one image (SAM 3's image detector)
add_executable(${PROJECT_NAME}
    demo.cpp
)

# test-sam3-tokenizer — the CLIP tokenizer's ids against Hugging Face tokenizers'
# (tokenizer-reference.py writes the cases)
add_executable(test-sam3-tokenizer
    tokenizer-test.cpp
)

# The peak working set (GetProcessMemoryInfo)
if(WIN32)
    target_link_libraries(${PROJECT_NAME} psapi)
endif()

# bench-sam3-encoder-ops — the ViT's attention and Linear shapes one node at a time:
# times, and the tiled attention against the scalar FA kernel and float64
add_executable(bench-sam3-encoder-ops
    encoder-ops.cpp
)
