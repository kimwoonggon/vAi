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

#include <cerrno>
#include <cstdio>
#include <sstream>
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

// The kernel GPU driver's per-process table (/sys/kernel/gpu/mem_info on phones):
//       pid:  24753      3748384768
//       pid:    877         7929856
//     total: ...
// The same rules as the app's tested parser (gpuBytesOf, JvmResourceProbe.kt): each line
// trimmed, "pid:" then the pid and the bytes; [pid] < 0 reads the "total:" line instead.
// -1 when the line is not there.
inline long long parseGpuMemInfo(const std::string& text, long long pid)
{
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line))
    {
        std::istringstream words(line);
        std::string tag;
        if (!(words >> tag))
            continue;
        if (pid >= 0)
        {
            long long p = -1, bytes = -1;
            if (tag == "pid:" && (words >> p >> bytes) && p == pid)
                return bytes;
        }
        else if (tag == "total:")
        {
            long long bytes = -1;
            return (words >> bytes) ? bytes : -1;
        }
    }
    return -1;
}

// This process's line of that table, MiB; on failure -1 and [why]: "missing" (no such file,
// e.g. desktop or the emulator), "denied" (the file is there but cannot be read: SELinux),
// "no line" (read, but this pid is not listed: no GPU memory yet, or another format).
inline double gpuMemInfoMiB(long long pid, std::string& why, const char* path = "/sys/kernel/gpu/mem_info")
{
    std::FILE* f = std::fopen(path, "r");
    if (!f)
    {
        why = errno == ENOENT ? "missing" : "denied";
        return -1;
    }
    std::string text;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0)
        text.append(buf, n);
    const bool failed = std::ferror(f);
    std::fclose(f);
    if (failed)
    {
        why = "denied";
        return -1;
    }
    const long long bytes = parseGpuMemInfo(text, pid);
    if (bytes < 0)
    {
        why = text.empty() ? "empty" : "no line";
        return -1;
    }
    why.clear();
    return double(bytes) / 1048576.0;
}

}   // namespace vai_app

#endif   // VAI_APP_PROCESS_MEMORY_H
