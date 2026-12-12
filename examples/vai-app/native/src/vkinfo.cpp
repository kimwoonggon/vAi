/*=============================================================================
  Written by   (contributor)
  Diagnostics  vulkanInfoJson (vkinfo.h). From examples/android-vla; here it also
               turns on portability enumeration where the loader offers it (macOS).
=============================================================================*/

#include "vkinfo.h"
#include <vulkan/vulkan.h>
#if defined(__ANDROID__)
    #include <sys/system_properties.h>
#endif
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace vai_app {

namespace {

std::string escape(const char* text)
{
    std::string out;
    for (const char* c = text; *c; ++c)
    {
        if (*c == '"' || *c == '\\')
            out += '\\';
        if (static_cast<unsigned char>(*c) >= 0x20)
            out += *c;
    }
    return out;
}

std::string version(uint32_t v)
{
    char text[32];
    snprintf(text, sizeof(text), "%u.%u.%u", VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v));
    return text;
}

// A flat JSON object written field by field.
class Object
{
    std::string text_ = "{";

    void key(const char* name)
    {
        if (text_.size() > 1)
            text_ += ',';
        text_ += '"';
        text_ += name;
        text_ += "\":";
    }

public:
    Object& str(const char* name, const std::string& value)
    {
        key(name);
        text_ += '"' + escape(value.c_str()) + '"';
        return *this;
    }
    Object& num(const char* name, uint64_t value)
    {
        key(name);
        text_ += std::to_string(value);
        return *this;
    }
    Object& flag(const char* name, bool value)
    {
        key(name);
        text_ += value ? "true" : "false";
        return *this;
    }
    Object& raw(const char* name, const std::string& json)
    {
        key(name);
        text_ += json;
        return *this;
    }
    std::string done() const { return text_ + "}"; }
};

bool hasExtension(const std::vector<VkExtensionProperties>& extensions, const char* name)
{
    for (const auto& e : extensions)
        if (strcmp(e.extensionName, name) == 0)
            return true;
    return false;
}

// The driver version as its vendor encodes it (NVIDIA 10.8.8.6, Intel on Windows 18.14,
// everyone else - Qualcomm, ARM, Samsung, AMD on Android, Mesa - the Vulkan 10.10.12 layout).
std::string driverVersion(uint32_t vendor, uint32_t v)
{
    char text[48];
    if (vendor == 0x10DE)
        snprintf(text, sizeof(text), "%u.%u.%u.%u", v >> 22, (v >> 14) & 0xFF, (v >> 6) & 0xFF, v & 0x3F);
    else
        snprintf(
            text, sizeof(text), "%u.%u.%u", VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v));
    return text;
}

const char* componentType(VkComponentTypeKHR t)
{
    switch (t)
    {
    case VK_COMPONENT_TYPE_FLOAT16_KHR:
        return "f16";
    case VK_COMPONENT_TYPE_FLOAT32_KHR:
        return "f32";
    case VK_COMPONENT_TYPE_FLOAT64_KHR:
        return "f64";
    case VK_COMPONENT_TYPE_SINT8_KHR:
        return "s8";
    case VK_COMPONENT_TYPE_SINT16_KHR:
        return "s16";
    case VK_COMPONENT_TYPE_SINT32_KHR:
        return "s32";
    case VK_COMPONENT_TYPE_UINT8_KHR:
        return "u8";
    case VK_COMPONENT_TYPE_UINT16_KHR:
        return "u16";
    case VK_COMPONENT_TYPE_UINT32_KHR:
        return "u32";
    default:
        return "other";
    }
}

// VK_KHR_cooperative_matrix's shape list (an instance-level command, looked up at run time:
// the NDK's libvulkan stub does not export it).
std::string cooperativeMatrixJson(VkInstance instance, VkPhysicalDevice device)
{
    const auto get = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    if (!get)
        return "[]";
    uint32_t count = 0;
    if (get(device, &count, nullptr) != VK_SUCCESS || count == 0)
        return "[]";
    std::vector<VkCooperativeMatrixPropertiesKHR> list(
        count, VkCooperativeMatrixPropertiesKHR{ .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR });
    if (get(device, &count, list.data()) != VK_SUCCESS)
        return "[]";
    std::string out = "[";
    for (uint32_t i = 0; i < count; ++i)
    {
        const auto& p = list[i];
        if (i)
            out += ',';
        out +=
            Object()
                .num("M", p.MSize)
                .num("N", p.NSize)
                .num("K", p.KSize)
                .str("aType", componentType(p.AType))
                .str("bType", componentType(p.BType))
                .str("cType", componentType(p.CType))
                .str("resultType", componentType(p.ResultType))
                .flag("saturating", p.saturatingAccumulation)
                .str("scope",
                     p.scope == VK_SCOPE_SUBGROUP_KHR ? "subgroup"
                     : p.scope == VK_SCOPE_WORKGROUP_KHR
                         ? "workgroup"
                         : "other")
                .done();
    }
    return out + "]";
}

std::string deviceJson(VkInstance instance, VkPhysicalDevice device)
{
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(device, &props);
    const uint32_t api = props.apiVersion;

    uint32_t extensionCount = 0;
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extensionCount, nullptr);
    std::vector<VkExtensionProperties> extensions(extensionCount);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extensionCount, extensions.data());

    // Feature / property structs, chained only as far as the device's version allows.
    VkPhysicalDeviceVulkan11Features f11{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
    VkPhysicalDeviceVulkan12Features f12{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    VkPhysicalDeviceVulkan13Features f13{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    VkPhysicalDeviceFeatures2 features{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    VkPhysicalDeviceVulkan11Properties p11{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES };
    VkPhysicalDeviceVulkan12Properties p12{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES };
    VkPhysicalDeviceVulkan13Properties p13{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES };
    VkPhysicalDeviceProperties2 properties{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR
    };
    const bool cmExt = hasExtension(extensions, "VK_KHR_cooperative_matrix");
    const bool v12 = api >= VK_API_VERSION_1_2, v13 = api >= VK_API_VERSION_1_3;
    if (v12)
    {
        features.pNext = &f11;
        f11.pNext = &f12;
        if (v13)
            f12.pNext = &f13;
        if (v13 && cmExt)
            f13.pNext = &fcm;
        properties.pNext = &p11;
        p11.pNext = &p12;
        if (v13)
            p12.pNext = &p13;
    }
    if (api >= VK_API_VERSION_1_1)
    {
        vkGetPhysicalDeviceFeatures2(device, &features);
        vkGetPhysicalDeviceProperties2(device, &properties);
    }

    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(device, &memory);
    std::string heaps = "[";
    for (uint32_t i = 0; i < memory.memoryHeapCount; ++i)
    {
        if (i)
            heaps += ',';
        heaps +=
            Object()
                .num("size", memory.memoryHeaps[i].size)
                .flag("deviceLocal", memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                .done();
    }
    heaps += "]";
    std::string types = "[";
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
    {
        const VkMemoryPropertyFlags f = memory.memoryTypes[i].propertyFlags;
        if (i)
            types += ',';
        types +=
            Object()
                .num("heap", memory.memoryTypes[i].heapIndex)
                .flag("deviceLocal", f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                .flag("hostVisible", f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
                .flag("hostCoherent", f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                .flag("hostCached", f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
                .done();
    }
    types += "]";

    const char* type =
        props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? "integrated"
        : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? "discrete"
        : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU  ? "virtual"
        : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU
            ? "cpu"
            : "other";
    const bool sync2 = v13 && f13.synchronization2;
    const bool fp16 = v12 && f12.shaderFloat16;
    const bool sb16 = v12 && f11.storageBuffer16BitAccess;
    std::string missing;
    auto need = [&](bool ok, const char* what) {
        if (!ok)
            missing += missing.empty() ? what : std::string(", ") + what;
    };
    need(v13, "Vulkan 1.3");
    need(sync2, "synchronization2");
    need(fp16, "shaderFloat16");
    need(sb16, "storageBuffer16BitAccess");

    return Object()
        .str("name", props.deviceName)
        .str("type", type)
        .str("api", version(api))
        .num("driverVersionRaw", props.driverVersion)
        .str("driverVersion", driverVersion(props.vendorID, props.driverVersion))
        .num("driverId", v12 ? p12.driverID : 0)
        .num("deviceId", props.deviceID)
        .str("conformanceVersion",
             v12 ? std::to_string(p12.conformanceVersion.major) + "." + std::to_string(p12.conformanceVersion.minor) +
                       "." + std::to_string(p12.conformanceVersion.subminor) + "." +
                       std::to_string(p12.conformanceVersion.patch)
                 : "")
        .str("driverName", v12 ? p12.driverName : "")
        .str("driverInfo", v12 ? p12.driverInfo : "")
        .num("vendorId", props.vendorID)
        .flag("synchronization2", sync2)
        .flag("shaderFloat16", fp16)
        .flag("shaderInt8", v12 && f12.shaderInt8)
        .flag("storageBuffer16BitAccess", sb16)
        .flag("uniformAndStorageBuffer16BitAccess", v12 && f11.uniformAndStorageBuffer16BitAccess)
        .flag("storageBuffer8BitAccess", v12 && f12.storageBuffer8BitAccess)
        .flag("shaderSubgroupExtendedTypes", v12 && f12.shaderSubgroupExtendedTypes)
        .flag("subgroupSizeControl", v13 && f13.subgroupSizeControl)
        .flag("computeFullSubgroups", v13 && f13.computeFullSubgroups)
        .flag("maintenance4", v13 && f13.maintenance4)
        .flag("shaderIntegerDotProduct", v13 && f13.shaderIntegerDotProduct)
        .flag("vulkanMemoryModel", v12 && f12.vulkanMemoryModel)
        .flag("timelineSemaphore", v12 && f12.timelineSemaphore)
        .flag("cooperativeMatrixExt", cmExt)
        .flag("cooperativeMatrix", cmExt && fcm.cooperativeMatrix)
        .raw("cooperativeMatrixProperties", cmExt ? cooperativeMatrixJson(instance, device) : "[]")
        .num("subgroupSize", v12 ? p11.subgroupSize : 0)
        .num("minSubgroupSize", v13 ? p13.minSubgroupSize : 0)
        .num("maxSubgroupSize", v13 ? p13.maxSubgroupSize : 0)
        .num("subgroupStages", v12 ? p11.subgroupSupportedStages : 0)
        .num("subgroupOps", v12 ? p11.subgroupSupportedOperations : 0)
        .num("maxStorageBufferRange", props.limits.maxStorageBufferRange)
        .num("maxMemoryAllocationSize", v12 ? p11.maxMemoryAllocationSize : 0)
        .num("maxBufferSize", v13 ? p13.maxBufferSize : 0)
        .num("maxMemoryAllocationCount", props.limits.maxMemoryAllocationCount)
        .num("maxComputeSharedMemorySize", props.limits.maxComputeSharedMemorySize)
        .num("maxComputeWorkGroupInvocations", props.limits.maxComputeWorkGroupInvocations)
        .num("maxComputeWorkGroupSizeX", props.limits.maxComputeWorkGroupSize[0])
        .num("maxComputeWorkGroupCountX", props.limits.maxComputeWorkGroupCount[0])
        .num("maxComputeWorkgroupSubgroups", v13 ? p13.maxComputeWorkgroupSubgroups : 0)
        .num("requiredSubgroupSizeStages", v13 ? p13.requiredSubgroupSizeStages : 0)
        .num("maxPushConstantsSize", props.limits.maxPushConstantsSize)
        .num("minStorageBufferOffsetAlignment", props.limits.minStorageBufferOffsetAlignment)
        .num("extensionCount", extensionCount)
        .raw("heaps", heaps)
        .raw("memoryTypes", types)
        .flag("meetsVaiRequirements", missing.empty())
        .str("missing", missing)
        .done();
}

}   // namespace


std::string vulkanInfoJson()
{
    uint32_t instanceApi = VK_API_VERSION_1_0;
    vkEnumerateInstanceVersion(&instanceApi);

    const VkApplicationInfo app{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vai-vkinfo",
        .apiVersion = VK_API_VERSION_1_3,
    };
    // macOS (KosmicKrisp, MoltenVK) lists its drivers only with portability enumeration on.
    uint32_t extCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> instanceExts(extCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &extCount, instanceExts.data());
    const bool portability = hasExtension(instanceExts, "VK_KHR_portability_enumeration");
    const char* portabilityExt = "VK_KHR_portability_enumeration";
    const VkInstanceCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .flags = portability ? VkInstanceCreateFlags(0x00000001) : VkInstanceCreateFlags(0),   // ENUMERATE_PORTABILITY_BIT_KHR
        .pApplicationInfo = &app,
        .enabledExtensionCount = portability ? 1u : 0u,
        .ppEnabledExtensionNames = portability ? &portabilityExt : nullptr,
    };
    VkInstance instance = VK_NULL_HANDLE;
    const VkResult result = vkCreateInstance(&info, nullptr, &instance);
    if (result != VK_SUCCESS)
        return Object()
            .str("instanceApi", version(instanceApi))
            .raw("devices", "[]")
            .str("error", "vkCreateInstance failed (VkResult " + std::to_string(int(result)) + ")")
            .done();

    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance, &count, devices.data());
    std::string list = "[";
    for (uint32_t i = 0; i < count; ++i)
    {
        if (i)
            list += ',';
        list += deviceJson(instance, devices[i]);
    }
    list += "]";
    vkDestroyInstance(instance, nullptr);
    return Object()
        .str("instanceApi", version(instanceApi))
        .raw("devices", list)
        .raw("system", systemJson())
        .str("error", "")
        .done();
}

std::string systemProperty(const char* name)
{
#if defined(__ANDROID__)
    char value[PROP_VALUE_MAX] = {};
    __system_property_get(name, value);
    return value;
#else
    (void)name;
    return {};
#endif
}

bool runningOnEmulator()
{
    // __ANDROID__ only says the OS; phone or emulator is a run-time question.
    if (systemProperty("ro.boot.qemu") == "1" || systemProperty("ro.kernel.qemu") == "1")
        return true;
    const std::string hardware = systemProperty("ro.hardware");
    return hardware.find("ranchu") != std::string::npos || hardware.find("goldfish") != std::string::npos;
}

std::string systemJson()
{
    return Object()
        .flag("android",
#if defined(__ANDROID__)
              true
#else
              false
#endif
              )
        .flag("emulator", runningOnEmulator())
        .str("socManufacturer", systemProperty("ro.soc.manufacturer"))
        .str("socModel", systemProperty("ro.soc.model"))
        .str("hardware", systemProperty("ro.hardware"))
        .str("vulkanHal", systemProperty("ro.hardware.vulkan"))
        .str("sdk", systemProperty("ro.build.version.sdk"))
        .done();
}

}   // namespace vai_app


namespace vai_app {

bool memoryBudgetMiB(double& usageMiB, double& budgetMiB)
{
    static VkInstance instance = VK_NULL_HANDLE;
    static VkPhysicalDevice device = VK_NULL_HANDLE;
    static PFN_vkGetPhysicalDeviceMemoryProperties2 getProps2 = nullptr;
    static int state = 0;   // 0: not tried, 1: ready, -1: not available
    if (state == 0)
    {
        state = -1;
        uint32_t extCount = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> exts(extCount);
        vkEnumerateInstanceExtensionProperties(nullptr, &extCount, exts.data());
        bool portability = false;
        for (const auto& e : exts)
            portability |= std::strcmp(e.extensionName, "VK_KHR_portability_enumeration") == 0;
        const char* portabilityExt = "VK_KHR_portability_enumeration";
        const VkApplicationInfo app{ .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "vai-monitor",
                                     .apiVersion = VK_API_VERSION_1_1 };
        const VkInstanceCreateInfo info{
            .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            .flags = portability ? VkInstanceCreateFlags(0x00000001) : VkInstanceCreateFlags(0),
            .pApplicationInfo = &app,
            .enabledExtensionCount = portability ? 1u : 0u,
            .ppEnabledExtensionNames = portability ? &portabilityExt : nullptr,
        };
        if (vkCreateInstance(&info, nullptr, &instance) != VK_SUCCESS)
            return false;
        uint32_t count = 1;
        VkPhysicalDevice first = VK_NULL_HANDLE;
        const VkResult r = vkEnumeratePhysicalDevices(instance, &count, &first);
        if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || count == 0)
            return false;
        uint32_t devExtCount = 0;
        vkEnumerateDeviceExtensionProperties(first, nullptr, &devExtCount, nullptr);
        std::vector<VkExtensionProperties> devExts(devExtCount);
        vkEnumerateDeviceExtensionProperties(first, nullptr, &devExtCount, devExts.data());
        bool budget = false;
        for (const auto& e : devExts)
            budget |= std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
        getProps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceMemoryProperties2"));
        if (!budget || !getProps2)
            return false;
        device = first;
        state = 1;
    }
    if (state != 1)
        return false;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT };
    VkPhysicalDeviceMemoryProperties2 p{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &b };
    getProps2(device, &p);
    double usage = 0, total = 0;
    for (uint32_t i = 0; i < p.memoryProperties.memoryHeapCount; ++i)
        if (p.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
        {
            usage += double(b.heapUsage[i]);
            total += double(b.heapBudget[i]);
        }
    usageMiB = usage / 1048576.0;
    budgetMiB = total / 1048576.0;
    return true;
}

}   // namespace vai_app
