#ifndef VAI_ENGINE_OWNED_BUFFER_H
#define VAI_ENGINE_OWNED_BUFFER_H

#include <eva-runtime.h>
#include <utility>

namespace vai {

/////////////////////////////////////////////////////////////////////////////////////////
// OwnedBuffer - an eva::Buffer its holder made with device.createBuffer() and frees.
//
// eva::Buffer is a handle: it frees nothing when it goes out of scope. A node or a
// net that makes its own small buffers (a causal mask, a counter, a random state)
// holds them as OwnedBuffer, so they go with it (vkDestroyBuffer + vkFreeMemory)
// instead of staying on the device after the model is unloaded. Passed on as an
// eva::Buffer, it hands out a plain handle (the holder still frees it). Not copyable:
// one owner; moving hands the buffer over.
/////////////////////////////////////////////////////////////////////////////////////////
struct OwnedBuffer : eva::Buffer
{
    OwnedBuffer() = default;
    OwnedBuffer(eva::Buffer buffer) : eva::Buffer(buffer) {}
    OwnedBuffer(const OwnedBuffer&) = delete;
    OwnedBuffer& operator=(const OwnedBuffer&) = delete;
    OwnedBuffer(OwnedBuffer&& other) noexcept : eva::Buffer(std::exchange(static_cast<eva::Buffer&>(other), {})) {}
    OwnedBuffer& operator=(OwnedBuffer&& other) noexcept
    {
        if (this != &other)
        {
            free();
            eva::Buffer::operator=(std::exchange(static_cast<eva::Buffer&>(other), {}));
        }
        return *this;
    }
    // Takes [buffer] over; one held before is freed (unless it is the same).
    OwnedBuffer& operator=(eva::Buffer buffer)
    {
        if (!(static_cast<const eva::Buffer&>(*this) == buffer))
            free();
        eva::Buffer::operator=(buffer);
        return *this;
    }
    ~OwnedBuffer() { free(); }

    // The caller made sure no submitted work still reads it (the nets wait theirs before
    // they go; a buffer replaced while in use must be waited first).
    void free()
    {
        if (*this)
            destroy();
        eva::Buffer::operator=(eva::Buffer{});
    }
};

} // namespace vai

#endif   // VAI_ENGINE_OWNED_BUFFER_H
