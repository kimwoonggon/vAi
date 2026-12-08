# EVA patches

`external/eva` stays at its upstream commit. vAi's changes to EVA are kept here as
`git format-patch` files, applied in name order on top of that commit:

| Patch | Change |
| --- | --- |
| 0001 | A destroyed command buffer is freed back to its pool (one-shot buffers no longer pile up per model load). |
| 0002 | One `VkPipelineCache` per device, with `pipelineCacheData()` to save it and `mergePipelineCache()` to seed it from an earlier run (header checked against the device). |
| 0003 | `Device::liveObjectCounts()`: live Vulkan objects per kind, as JSON (leak checks). |

## How they are applied

The top-level `CMakeLists.txt` calls `vai_apply_eva_patches` (`patches/eva/apply-patches.cmake`)
before it adds EVA (and a build configures again when a patched EVA file changes, e.g. a reset), so every build (desktop, Android, pyvai, the app's
`tools/build_native.sh` and `tools/build_android.sh`) brings the checkout to upstream plus
every patch. A patch already applied is skipped (`git apply --reverse --check`); one that
neither applies nor is already there stops the configure with the reason.

The submodule's working tree is left patched; the superproject never records a new
submodule commit. To go back to plain upstream: `git -C external/eva checkout -- .`

## Updating

Make the change on a local branch inside `external/eva` (one commit per change), then
regenerate the files from the upstream commit the superproject records:

```sh
git -C external/eva format-patch -o ../../patches/eva <upstream-commit>..HEAD
```

When the superproject moves the submodule to a newer upstream commit, rebase that branch
onto it and regenerate; drop a patch once upstream has the change.
