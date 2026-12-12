# vAi demo app - the native side: one JNI library, libvai_app, that the Compose app loads.
#
#   libvai_app          JNI bridge (src/vai_app_jni.cpp) over the models' own C++ code
#                       (models/*/net.h, *-weights.h, processing.h), driven the way each
#                       model's demo.cpp / examples/chat-* drive it (src/text_engines.cpp)
#   vai-app-cli         the same engines without a JVM: one prompt, streamed to stdout
#   vai-app-load-cycles load / unload models in one process: memory and token ids per cycle
#   vai-engine-memory-test  CTest: BufferPool::trim and DescriptorSetPool on the device
#                       (a quick manual check, and what the smoke tests compare against)
#
# Desktop (macOS arm64, Release only):  tools/build_native.sh
# Android (arm64-v8a, NDK, API 33+):     tools/build_android.sh. The same sources; the .spv
#   files are read from the app's private files/shaders (VAI_SHADER_DIR; the app copies
#   them out of its assets), each model's own under files/shaders/models/<impl>/<model>.
#   vai-app-vkinfo (Android only) prints the Vulkan driver against vAi's needs.
cmake_minimum_required(VERSION 3.20)

project(vai-app-native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)   # vAi and EVA end up in a shared library

if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    message(FATAL_ERROR "vai-app builds Release only (a Debug vAi asks for the validation layers)")
endif()

# vAi itself (and EVA), with no model demos.
get_filename_component(VAI_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../.. ABSOLUTE)
set(VAI_BUILD_MODEL_DEMO OFF CACHE BOOL "" FORCE)
add_subdirectory(${VAI_ROOT} vai)

# The models with kernels of their own (lfm2vl, ...) find their .spv folder through
# <IMPL>_<MODEL>_SHADER_OUTPUT_DIR, which vAi's root list sets in its own scope.
get_directory_property(VAI_APP_MODEL_SHADER_DEFS DIRECTORY ${VAI_ROOT} DEFINITION VAI_MODEL_SHADER_DEFINITIONS)
get_directory_property(VAI_APP_MODEL_SHADER_TARGETS DIRECTORY ${VAI_ROOT} DEFINITION VAI_MODEL_SHADER_TARGETS)
if(ANDROID)
    # On the phone the build's folders do not exist: <files>/shaders/models/<impl>/<model>.
    if(NOT VAI_SHADER_DIR)
        message(FATAL_ERROR "Android: set VAI_SHADER_DIR (tools/build_android.sh does)")
    endif()
    set(remapped "")
    foreach(def ${VAI_APP_MODEL_SHADER_DEFS})
        string(REGEX REPLACE "=\"?.*/([^/]+)/([^/]+)/shaders\"?$" "=\"${VAI_SHADER_DIR}/models/\\1/\\2\"" def "${def}")
        list(APPEND remapped "${def}")
    endforeach()
    set(VAI_APP_MODEL_SHADER_DEFS ${remapped})
    message(STATUS "vai-app: model shader folders ${VAI_APP_MODEL_SHADER_DEFS}")
endif()

if(ANDROID)
    # The NDK's libvulkan (API 33+ exports the Vulkan 1.3 commands EVA calls).
    add_library(Vulkan::Vulkan INTERFACE IMPORTED)
    set_target_properties(Vulkan::Vulkan PROPERTIES INTERFACE_LINK_LIBRARIES vulkan)
else()
    find_package(Vulkan REQUIRED)
endif()

set(ENGINE_SOURCES src/text_engines.cpp src/sam3_engine.cpp src/faceswap_engine.cpp src/vad_engine.cpp src/asr_engine.cpp src/vkinfo.cpp src/splat_engine.cpp)

# The JNI bridge. Only the JNI headers are needed (the JVM is already running).
if(NOT ANDROID)
    find_package(JNI REQUIRED)
endif()
add_library(vai_app SHARED src/vai_app_jni.cpp ${ENGINE_SOURCES})
target_link_libraries(vai_app PRIVATE vAi Vulkan::Vulkan)
if(NOT ANDROID)
    target_include_directories(vai_app PRIVATE ${JNI_INCLUDE_DIRS})
else()
    target_link_libraries(vai_app PRIVATE log android)
    target_link_options(vai_app PRIVATE "-Wl,-z,max-page-size=16384")
endif()

if(ANDROID)
    add_executable(vai-app-vkinfo src/vkinfo_main.cpp src/vkinfo.cpp)
    target_link_libraries(vai-app-vkinfo PRIVATE Vulkan::Vulkan log)
endif()

add_executable(vai-app-cli src/cli_main.cpp ${ENGINE_SOURCES})
target_link_libraries(vai-app-cli PRIVATE vAi Vulkan::Vulkan)

# Load/unload cycles in one process: memory per cycle and greedy token ids (tools/run_all.sh).
add_executable(vai-app-load-cycles tests/load_cycles.cpp ${ENGINE_SOURCES})
target_include_directories(vai-app-load-cycles PRIVATE src)
target_link_libraries(vai-app-load-cycles PRIVATE vAi Vulkan::Vulkan)

# What a model unload gives back (BufferPool::trim, DescriptorSetPool), on the real device.
add_executable(vai-engine-memory-test tests/engine_memory_test.cpp)
target_link_libraries(vai-engine-memory-test PRIVATE vAi Vulkan::Vulkan)
enable_testing()
add_test(NAME vai_engine_memory COMMAND vai-engine-memory-test)

# The kernel GPU table's parser (the harness's GPU column), no device needed.
add_executable(vai-app-meminfo-test tests/meminfo_test.cpp)
target_include_directories(vai-app-meminfo-test PRIVATE src)
add_test(NAME vai_app_meminfo COMMAND vai-app-meminfo-test)

foreach(target vai_app vai-app-cli vai-app-load-cycles vai-engine-memory-test)
    if(ANDROID)
        target_link_libraries(${target} PRIVATE log)
    endif()
    # VAI_DATA_DIR: the weights headers' default loaders spell their paths with it; the app
    # never calls those (it hands each loader the folder the user downloaded to).
    target_compile_definitions(${target} PRIVATE ${VAI_APP_MODEL_SHADER_DEFS} VAI_DATA_DIR="${VAI_ROOT}/data")
    if(VAI_APP_MODEL_SHADER_TARGETS)
        add_dependencies(${target} ${VAI_APP_MODEL_SHADER_TARGETS})
    endif()
endforeach()
