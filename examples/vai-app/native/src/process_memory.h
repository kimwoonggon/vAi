/*=============================================================================
  Written by   (contributor)
  Header       The process's memory, as the app and its load/unload test report
               it (MiB):
                 resident   pages in RAM (task_info / VmRSS)
                 peak       the highest resident so far
                 footprint  what the OS charges the process: on Apple silicon
                            this includes the GPU's buffers (unified memory),
                            which resident does not show (task_vm_info
                            phys_footprint, the `footprint` tool's number).
                            Android/Linux: PSS (/proc/self/smaps_rollup), what
                            the system charges the app; it holds the GPU's
                            buffers only as far as the driver maps them into
                            the process (on the emulator gfxstream keeps them
                            in the host's process), so it falls back to resident.
=============================================================================*/

#ifndef VAI_APP_PROCESS_MEMORY_H
#define VAI_APP_PROCESS_MEMORY_H

#include <string>

#if defined(__APPLE__)
    #include <mach/mach.h>
#elif defined(__ANDROID__) || defined(__linux__)
    #include <fstream>
#endif

namespace vai_app {

struct ProcessMemory
{
    double residentMiB = 0;
    double peakMiB = 0;
    double footprintMiB = 0;
};

inline ProcessMemory processMemory()
{
    ProcessMemory m;
#if defined(__APPLE__)
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) == KERN_SUCCESS)
    {
        m.residentMiB = double(info.resident_size) / 1048576.0;
        m.peakMiB = double(info.resident_size_max) / 1048576.0;
    }
    task_vm_info_data_t vm{};
    count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &count) == KERN_SUCCESS)
        m.footprintMiB = double(vm.phys_footprint) / 1048576.0;
#elif defined(__ANDROID__) || defined(__linux__)
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line))
    {
        if (line.rfind("VmRSS:", 0) == 0)
            m.residentMiB = std::stod(line.substr(6)) / 1024.0;
        if (line.rfind("VmHWM:", 0) == 0)
            m.peakMiB = std::stod(line.substr(6)) / 1024.0;
    }
    m.footprintMiB = m.residentMiB;
    std::ifstream rollup("/proc/self/smaps_rollup");
    while (std::getline(rollup, line))
        if (line.rfind("Pss:", 0) == 0)
        {
            m.footprintMiB = std::stod(line.substr(4)) / 1024.0;
            break;
        }
#endif
    return m;
}

inline std::string processMemoryJson()
{
    const ProcessMemory m = processMemory();
    return "{\"residentMiB\":" + std::to_string(m.residentMiB) + ",\"peakMiB\":" + std::to_string(m.peakMiB) +
           ",\"footprintMiB\":" + std::to_string(m.footprintMiB) + "}";
}

}   // namespace vai_app

#endif   // VAI_APP_PROCESS_MEMORY_H
