/*=============================================================================
  Written by   (contributor)
  EVA extras   EVA device features the app uses when the EVA it is built with
               has them.
=============================================================================*/
#pragma once

// EVA device features the app uses when the EVA it is built with has them: a pipeline
// cache kept between runs, and live object counts for leak hunting. Upstream EVA does not
// have them yet; the app then builds and runs without (shaders compile every run, counts
// read "{}").

#include "eva-runtime.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vaiapp {

template <class D>
bool mergePipelineCache(D& device, const void* data, size_t size)
{
    if constexpr (requires { device.mergePipelineCache(data, size); })
        return device.mergePipelineCache(data, size);
    else
        return false;
}

template <class D>
std::vector<uint8_t> pipelineCacheData(const D& device)
{
    if constexpr (requires { device.pipelineCacheData(); })
        return device.pipelineCacheData();
    else
        return {};
}

template <class D>
std::string liveObjectCounts(const D& device)
{
    if constexpr (requires { device.liveObjectCounts(); })
        return device.liveObjectCounts();
    else
        return "{}";
}

}   // namespace vaiapp
