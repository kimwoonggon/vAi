/*=============================================================================
  Written by   (contributor)
  Test         vai-engine-memory-test: what a model unload gives back, on the real
               device (CTest: vai_engine_memory; tools/run_all.sh).

               BufferPool (vai/engine/buffer-pool.h)
                 1 without trim(), a released buffer stays pooled and is reused
                   (the behaviour before trim existed)
                 2 trim() frees exactly the idle buffers: ones still held are
                   untouched and keep working
                 3 after trim(), a request allocates again and works
                 4 a pool that dies frees what it holds (each net owns one)
                 5 the memory stops growing: 16 rounds of 512 MiB (6 dropped pools, 10 trims)
                 6 request / release from several threads keep the books right
               DescriptorSetPool (vai/engine/descriptor-set-pool.h)
                 7 it grows by blocks: far more sets than one block, with the
                   largest layout vAi binds, and no abort
                 8 the engine's own pool (gVaiDestSetPool) hands out more sets
                   than the fixed pool it replaced could (5000 sets / 10000
                   storage descriptors): that one aborted the sixth model load

  Exits 1 on the first failed check; prints one line per check.
=============================================================================*/

#include "../src/process_memory.h"

#include "vai/engine/buffer-pool.h"
#include "vai/engine/descriptor-set-pool.h"
#include "vai/engine/neural-net.h"
#include "vai/nodes/common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <thread>
#include <vector>

namespace {

int gChecks = 0;

#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        ++gChecks;                                                         \
        if (!(cond)) {                                                     \
            std::printf("FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond);    \
            std::printf(__VA_ARGS__);                                      \
            std::printf("\n");                                             \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

constexpr size_t kMiB = 1024 * 1024;
constexpr auto kStorage = eva::BUFFER_USAGE::STORAGE_BUFFER;
constexpr auto kDevice = eva::MEMORY_PROPERTY::DEVICE_LOCAL;
constexpr auto kHost = eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT;

std::shared_ptr<vai::BufferPool> newPool()
{
    return std::make_shared<vai::BufferPool>(vai::BufferPoolConfig{ vai::getVaiDevice(), 0 });
}

void pooledBuffersAreReusedWithoutTrim()
{
    auto pool = newPool();
    eva::Buffer first;
    {
        auto b = pool->requestBuffer(kStorage, kDevice, kMiB);
        first = b.buffer;
    }
    CHECK(pool->stats().pooledBuffers == 1, "released buffer pooled");
    auto again = pool->requestBuffer(kStorage, kDevice, kMiB);
    CHECK(again.buffer == first, "same buffer handed out again");
    CHECK(pool->stats().pooledBuffers == 0 && pool->stats().allocatedBytes == kMiB, "one allocation in all");
    std::printf("ok 1 pooled buffers are reused without trim\n");
}

void trimFreesOnlyIdleBuffers()
{
    auto pool = newPool();
    eva::Buffer a, b;
    auto held = pool->requestBuffer(kStorage, kHost, 3 * kMiB);
    {
        auto pa = pool->requestBuffer(kStorage, kDevice, 1 * kMiB);
        auto pb = pool->requestBuffer(kStorage, kDevice, 2 * kMiB);
        a = pa.buffer;
        b = pb.buffer;
    }
    auto s = pool->stats();
    CHECK(s.pooledBuffers == 2 && s.pooledBytes == 3 * kMiB && s.allocatedBytes == 6 * kMiB,
          "before trim: %zu pooled, %zu B pooled, %zu B allocated", s.pooledBuffers, s.pooledBytes, s.allocatedBytes);

    const size_t freed = pool->trim();
    CHECK(freed == 3 * kMiB, "freed %zu", freed);
    CHECK(!a && !b, "the idle buffers are destroyed (their handles are empty)");
    CHECK((bool)held.buffer, "the held buffer is untouched");
    s = pool->stats();
    CHECK(s.pooledBuffers == 0 && s.allocatedBytes == 3 * kMiB, "after trim: %zu pooled, %zu B allocated",
          s.pooledBuffers, s.allocatedBytes);

    // The held buffer still works: write, read back.
    uint8_t* p = held.buffer.map();
    CHECK(p != nullptr, "map");
    std::memset(p, 0x5a, 3 * kMiB);
    CHECK(p[0] == 0x5a && p[3 * kMiB - 1] == 0x5a, "read back");
    held.buffer.unmap();
    CHECK(pool->trim() == 0, "nothing idle: nothing freed");
    std::printf("ok 2 trim frees exactly the idle buffers\n");
}

void requestAfterTrimAllocatesAgain()
{
    auto pool = newPool();
    { auto x = pool->requestBuffer(kStorage, kHost, kMiB); }
    pool->trim();
    {
        auto y = pool->requestBuffer(kStorage, kHost, kMiB);
        CHECK((bool)y.buffer, "new allocation");
        uint8_t* p = y.buffer.map();
        p[0] = 7;
        CHECK(p[0] == 7, "works");
        y.buffer.unmap();
        CHECK(pool->stats().allocatedBytes == kMiB, "counted once");
    }
    CHECK(pool->stats().pooledBuffers == 1, "and pooled again on release");
    std::printf("ok 3 a request after trim allocates again\n");
}

void aDyingPoolFreesWhatItHolds()
{
    eva::Buffer handle;
    {
        auto pool = newPool();
        auto b = pool->requestBuffer(kStorage, kDevice, kMiB);
        handle = b.buffer;
    }   // b back to the pool, then the pool's last reference goes
    CHECK(!handle, "the pool's destructor destroyed the buffer");
    std::printf("ok 4 a dying pool frees what it holds\n");
}

// One round: kCount buffers of kEach, touched, then given back through `free`.
template <typename Free>
double roundFootprint(const std::shared_ptr<vai::BufferPool>& pool, Free&& free)
{
    constexpr size_t kEach = 64 * kMiB, kCount = 8;
    {
        std::vector<vai::PooledBuffer> bufs;
        for (size_t i = 0; i < kCount; ++i)
        {
            bufs.push_back(pool->requestBuffer(kStorage, kHost, kEach));
            std::memset(bufs.back().buffer.map(), 1, kEach);   // touch: make the pages real
            bufs.back().buffer.unmap();
        }
    }
    free();
    return vai_app::processMemory().footprintMiB;
}

// A dropped pool's memory goes back to the OS at once. After trim() it may not:
// trim waits the queues idle, and KosmicKrisp then holds the freed memory for a
// round or two before releasing it (bounded; without the wait it drops at once).
// So the check is that the footprint stops growing; before the fix every round
// added its 512 MiB for good.
void memoryStopsGrowing()
{
    constexpr double kRound = 512;
    const double start = vai_app::processMemory().footprintMiB;
    std::vector<double> afterDeath, afterTrim;
    for (int r = 0; r < 6; ++r)   // a fresh pool per round, dropped: like a model unload
    {
        auto pool = newPool();
        afterDeath.push_back(roundFootprint(pool, [&pool] { pool.reset(); }));
    }
    auto live = newPool();         // one long-lived pool, trimmed: like Tensor::pool()
    for (int r = 0; r < 10; ++r)
        afterTrim.push_back(roundFootprint(live, [&live] { live->trim(); }));
    std::printf("   footprint MiB from %.0f; pools dropped:", start);
    for (double f : afterDeath)
        std::printf(" %.0f", f);
    std::printf("; one pool trimmed:");
    for (double f : afterTrim)
        std::printf(" %.0f", f);
    std::printf("\n");
    CHECK(afterDeath.back() - start < 0.25 * kRound, "dropped pools: every round's memory back at once");
    // The driver's cache settles at one of a few sizes in no fixed order (here up to
    // ~2.6 rounds' worth), so the check is a bound: no round above 3 rounds' worth. A
    // pool that kept its buffers would pass it by the fourth round and reach 10 x 512.
    const double peak = *std::max_element(afterTrim.begin(), afterTrim.end());
    CHECK(peak - start < 3 * kRound, "trimmed pool: bounded (peak %.0f MiB over 10 rounds)", peak - start);
    std::printf("ok 5 memory stops growing over 16 alloc/free rounds of 512 MiB\n");
}

void threadsKeepTheBooks()
{
    auto pool = newPool();
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t)
        threads.emplace_back([&pool, t] {
            for (int i = 0; i < 300; ++i)
            {
                auto b = pool->requestBuffer(kStorage, kDevice, size_t(4096) * (1 + (i + t) % 5));
                (void)b;
            }
        });
    for (auto& th : threads)
        th.join();
    auto s = pool->stats();
    CHECK(s.pooledBytes == s.allocatedBytes, "all back: %zu pooled of %zu", s.pooledBytes, s.allocatedBytes);
    CHECK(pool->trim() == s.allocatedBytes && pool->stats().allocatedBytes == 0, "trim frees them all");
    std::printf("ok 6 request/release from 4 threads keep the books right\n");
}

eva::DescriptorSetLayout layoutWith(uint32_t storage, uint32_t uniform)
{
    eva::DescriptorSetLayoutDesc desc;
    uint32_t binding = 0;
    for (uint32_t i = 0; i < storage; ++i, ++binding)
        desc.bindings[binding] = { binding, eva::DESCRIPTOR_TYPE::STORAGE_BUFFER, 1, eva::SHADER_STAGE::COMPUTE };
    for (uint32_t i = 0; i < uniform; ++i, ++binding)
        desc.bindings[binding] = { binding, eva::DESCRIPTOR_TYPE::UNIFORM_BUFFER, 1, eva::SHADER_STAGE::COMPUTE };
    return vai::getVaiDevice().createDescriptorSetLayout(std::move(desc));
}

void descriptorPoolGrowsByBlocks()
{
    vai::DescriptorSetPool pool(vai::getVaiDevice(), 8);
    auto widest = layoutWith(21, 1);   // the most any vAi shader binds
    std::vector<eva::DescriptorSet> sets;
    for (int i = 0; i < 100; ++i)
        sets.push_back(pool(widest));
    CHECK(pool.setCount() == 100 && pool.blockCount() == 13, "%zu sets in %zu blocks", pool.setCount(),
          pool.blockCount());
    for (auto& s : sets)
        CHECK((bool)s, "every set valid");
    pool.destroy();
    CHECK(!pool && pool.blockCount() == 0, "destroy empties it");
    std::printf("ok 7 the descriptor pool grows by blocks (100 widest sets, blocks of 8)\n");
}

void enginePoolOutgrowsTheOldFixedOne()
{
    vai::getVaiDevice();   // binds gVaiDestSetPool
    auto layout = layoutWith(4, 1);
    const size_t start = vai::gVaiDestSetPool.setCount();
    for (int i = 0; i < 6000; ++i)   // 6000 sets, 24000 storage descriptors: past 5000 / 10000
        (void)vai::gVaiDestSetPool(layout);
    CHECK(vai::gVaiDestSetPool.setCount() == start + 6000, "all handed out");
    std::printf("ok 8 gVaiDestSetPool hands out 6000 sets (%zu blocks), past the old 5000-set pool\n",
                vai::gVaiDestSetPool.blockCount());
}

}   // namespace

int main()
{
#if defined(__APPLE__)
    const char* icd = "/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json";
    if (!getenv("VK_ICD_FILENAMES") && std::filesystem::exists(icd))
        setenv("VK_ICD_FILENAMES", icd, 0);
#endif
    pooledBuffersAreReusedWithoutTrim();
    trimFreesOnlyIdleBuffers();
    requestAfterTrimAllocatesAgain();
    aDyingPoolFreesWhatItHolds();
    memoryStopsGrowing();
    threadsKeepTheBooks();
    descriptorPoolGrowsByBlocks();
    enginePoolOutgrowsTheOldFixedOne();
    std::printf("vai-engine-memory-test: all %d checks passed\n", gChecks);
    return 0;
}
