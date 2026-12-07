/*=============================================================================
  Written by   (contributor)
  Diagnostics  What the phone's Vulkan driver offers, against what vAi / EVA
               need: Vulkan 1.3 with synchronization2 (EVA's runtime refuses to
               start without it), shaderFloat16 and storageBuffer16BitAccess (the
               FP16 attention / linear shaders), subgroup size control (the
               linear / attention tuning), and the limits a big weight meets
               (maxStorageBufferRange, maxMemoryAllocationSize, the heaps).
               One JSON object; its own VkInstance, so it runs before (and
               apart from) EVA's.
=============================================================================*/

#ifndef VAI_APP_VKINFO_H
#define VAI_APP_VKINFO_H

#include <string>

namespace vai_app {

// {"instanceApi": "1.3.x", "devices": [{...}], "system": {...}, "error": "..."} - never throws.
std::string vulkanInfoJson();

// An Android system property ("" when unset, or off Android).
std::string systemProperty(const char* name);

// True on the Android emulator (ro.boot.qemu / ro.kernel.qemu / ranchu, goldfish hardware).
bool runningOnEmulator();

// {"android", "emulator", "socManufacturer", "socModel", "hardware", "vulkanHal", "sdk"}
std::string systemJson();

}   // namespace vai_app

#endif   // VAI_APP_VKINFO_H
