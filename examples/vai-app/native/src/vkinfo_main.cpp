/*=============================================================================
  Written by   (contributor)
  Tool         vai-app-vkinfo: the Vulkan driver against vAi's needs, as JSON on
               stdout (vkinfo.h), for adb shell before the app runs anything.
=============================================================================*/

#include "vkinfo.h"

#include <cstdio>

int main()
{
    std::printf("%s\n", vai_app::vulkanInfoJson().c_str());
    std::printf("%s\n", vai_app::systemJson().c_str());
    return 0;
}
