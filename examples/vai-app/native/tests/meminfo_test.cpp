/*=============================================================================
  Written by   (contributor)
  Test         parseGpuMemInfo on the kernel GPU table as a phone writes it
               (leading spaces, "pid:", several spaces), the same cases as the
               app's JvmResourceProbeTest; and the reasons gpuMemInfoMiB gives.
=============================================================================*/

#include "process_memory.h"

#include <cstdio>
#include <fstream>

using namespace vai_app;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

int main()
{
    const std::string phone = "      pid:  24753      3748384768\n      pid:    877         7929856\n"
                              "     total:  3756314624\n";
    CHECK(parseGpuMemInfo(phone, 24753) == 3748384768LL);
    CHECK(parseGpuMemInfo(phone, 877) == 7929856LL);
    CHECK(parseGpuMemInfo(phone, 2475) == -1);           // a prefix of a listed pid is not it
    CHECK(parseGpuMemInfo(phone, -1) == 3756314624LL);   // total
    CHECK(parseGpuMemInfo("pid: 5 10\n", 5) == 10);      // no indentation
    CHECK(parseGpuMemInfo("\tpid:\t5\t10\n", 5) == 10);  // tabs
    CHECK(parseGpuMemInfo("", 5) == -1);
    CHECK(parseGpuMemInfo("5 10\n", 5) == -1);           // no "pid:": not this format

    std::string why;
    CHECK(gpuMemInfoMiB(1, why, "/nonexistent/mem_info") < 0 && why == "missing");
    const char* tmp = "meminfo_test.txt";
    std::ofstream(tmp) << phone;
    CHECK(gpuMemInfoMiB(877, why, tmp) > 7.5 && why.empty());
    CHECK(gpuMemInfoMiB(1, why, tmp) < 0 && why == "no line");
    std::remove(tmp);

    std::printf(failures ? "meminfo_test: %d failed\n" : "meminfo_test: OK\n", failures);
    return failures ? 1 : 0;
}
