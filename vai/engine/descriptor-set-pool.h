#ifndef VAI_ENGINE_DESCRIPTOR_SET_POOL_H
#define VAI_ENGINE_DESCRIPTOR_SET_POOL_H

#include "eva-runtime.h"
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace vai {

/////////////////////////////////////////////////////////////////////////////////////////
// DescriptorSetPool - where every node takes its descriptor sets (gVaiDestSetPool).
//
// Nodes keep their sets for their whole life and never hand them back, so one
// fixed-size VkDescriptorPool runs out after a few model loads in one process:
// vkAllocateDescriptorSets fails and eva aborts. This grows instead: it hands
// out sets from blocks (VkDescriptorPools) of kSetsPerBlock sets and opens a new
// block when the current one is full.
//
// It counts sets, not descriptors, so a block reserves enough descriptors for
// every set to be the largest vAi binds (kStoragePerSet storage buffers,
// kUniformPerSet uniform buffers); the set count is then the only limit a block
// can reach. Raise them if a shader ever binds more.
//
// Same call surface as the eva::DescriptorPool it replaces: pool(layout),
// destroy(), bool. Sets are still not freed one by one (eva's pool has no
// FREE_DESCRIPTOR_SET); blocks live until destroy().
/////////////////////////////////////////////////////////////////////////////////////////
class DescriptorSetPool
{
public:
    static constexpr uint32_t kSetsPerBlock = 1024;
    static constexpr uint32_t kStoragePerSet = 24;   // the most any vAi shader binds today: 21
    static constexpr uint32_t kUniformPerSet = 2;    // today: 1

    DescriptorSetPool() = default;
    explicit DescriptorSetPool(eva::Device device, uint32_t setsPerBlock = kSetsPerBlock)
    : device_(device)
    , setsPerBlock_(setsPerBlock)
    {
    }

    DescriptorSetPool(const DescriptorSetPool&) = delete;
    DescriptorSetPool& operator=(const DescriptorSetPool&) = delete;

    DescriptorSetPool& operator=(DescriptorSetPool&& other) noexcept
    {
        if (this != &other)
        {
            std::scoped_lock lock(mutex_, other.mutex_);
            device_ = other.device_;
            setsPerBlock_ = other.setsPerBlock_;
            blocks_ = std::move(other.blocks_);
            usedInBlock_ = other.usedInBlock_;
            totalSets_ = other.totalSets_;
            other.device_ = eva::Device{};
            other.blocks_.clear();
            other.usedInBlock_ = other.totalSets_ = 0;
        }
        return *this;
    }

    explicit operator bool() const { return (bool)device_; }

    eva::DescriptorSet operator()(eva::DescriptorSetLayout layout)
    {
        std::lock_guard lock(mutex_);
        if (blocks_.empty() || usedInBlock_ == setsPerBlock_)
        {
            blocks_.push_back(device_.createDescriptorPool(
                { .maxTypes = { eva::DESCRIPTOR_TYPE::STORAGE_BUFFER <= int(setsPerBlock_ * kStoragePerSet),
                                eva::DESCRIPTOR_TYPE::UNIFORM_BUFFER <= int(setsPerBlock_ * kUniformPerSet) },
                  .maxSets = setsPerBlock_ }));
            usedInBlock_ = 0;
        }
        ++usedInBlock_;
        ++totalSets_;
        return blocks_.back()(layout);
    }

    // Destroys every block (and with it every set handed out). A device child:
    // call before destroying the device. The pool is empty and unbound after.
    void destroy()
    {
        std::lock_guard lock(mutex_);
        for (auto& block : blocks_)
            block.destroy();
        blocks_.clear();
        usedInBlock_ = totalSets_ = 0;
        device_ = eva::Device{};
    }

    // Destroys every block but stays bound to the device: for when no node holds a set any more
    // (every net that took sets from here is gone, its GPU work waited), e.g. after the last
    // model was unloaded. Without it the blocks only grow: sets are never freed one by one.
    // Returns the number of blocks destroyed.
    size_t reset()
    {
        std::lock_guard lock(mutex_);
        const size_t n = blocks_.size();
        for (auto& block : blocks_)
            block.destroy();
        blocks_.clear();
        usedInBlock_ = totalSets_ = 0;
        return n;
    }

    size_t blockCount() const
    {
        std::lock_guard lock(mutex_);
        return blocks_.size();
    }

    size_t setCount() const
    {
        std::lock_guard lock(mutex_);
        return totalSets_;
    }

private:
    mutable std::mutex mutex_;
    eva::Device device_;
    uint32_t setsPerBlock_ = kSetsPerBlock;
    std::vector<eva::DescriptorPool> blocks_;
    uint32_t usedInBlock_ = 0;
    size_t totalSets_ = 0;
};

}   // namespace vai

#endif   // VAI_ENGINE_DESCRIPTOR_SET_POOL_H
