/*=============================================================================
  Written by   (contributor)
  Diagnostics  What libvai_app reports (build, Vulkan device against vAi's
               needs, vAi's own device view, process memory) as the
               Diagnostics tab's sections; every JVM target. The platform adds
               its system rows (desktop: the JVM's; Android: the device's).
=============================================================================*/

package ai.vai.app.diag

import ai.vai.app.engine.VaiNative
import ai.vai.app.ui.mib
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.longOrNull

open class NativeDiagnostics : DiagnosticsSource {

    /** The host: OS, memory, cores (the desktop adds the JVM's view). */
    open fun systemRows(): List<DiagRow> {
        val rt = Runtime.getRuntime()
        return listOf(
            DiagRow("OS", "${System.getProperty("os.name")} ${System.getProperty("os.version")} (${System.getProperty("os.arch")})"),
            DiagRow("CPU cores", rt.availableProcessors().toString()),
            DiagRow("Heap used / max", "${mib(rt.totalMemory() - rt.freeMemory())} / ${mib(rt.maxMemory())}"),
        )
    }


    override fun collect(): List<DiagSection> {
        val out = ArrayList<DiagSection>()
        val nativeError = VaiNative.loadError
        val build = if (nativeError == null) parse(VaiNative.buildInfo()) else null

        out += DiagSection("vAi native", buildList {
            add(DiagRow("libvai_app", nativeError ?: "loaded", good = nativeError == null))
            build?.let {
                add(DiagRow("Platform", it.str("platform")))
                add(DiagRow("Shader folder (SPIR-V)", it.str("shaderDir")))
                add(DiagRow("Model kinds", it.str("kinds")))
                add(DiagRow("VK_ICD_FILENAMES", it.str("icd").ifEmpty { "(loader default)" }))
                add(DiagRow("Compiled", it.str("compiled")))
            }
        })

        if (nativeError == null) {
            val vk = parse(VaiNative.vulkanInfo())
            val err = vk.str("error")
            val devices = vk["devices"]?.jsonArray.orEmpty()
            out += DiagSection("Vulkan", buildList {
                add(DiagRow("Instance API", vk.str("instanceApi")))
                if (err.isNotEmpty()) add(DiagRow("Error", err, good = false))
                add(DiagRow("Devices", devices.size.toString(), good = devices.isNotEmpty()))
            })
            for ((i, d) in devices.withIndex()) {
                val o = d.jsonObject
                out += DiagSection("GPU $i: ${o.str("name")}", buildList {
                    add(DiagRow("Type", o.str("type")))
                    add(DiagRow("Vulkan API", o.str("api"), good = o.str("api").startsWith("1.3") || o.str("api").startsWith("1.4")))
                    add(DiagRow("Driver", "${o.str("driverName")} ${o.str("driverInfo")}".trim()))
                    add(DiagRow("Driver version", o.str("driverVersion")))
                    add(DiagRow("Conformance", o.str("conformanceVersion")))
                    add(DiagRow("FP16 arithmetic (shaderFloat16)", yes(o.flag("shaderFloat16")), good = o.flag("shaderFloat16")))
                    add(DiagRow("16-bit storage", yes(o.flag("storageBuffer16BitAccess")), good = o.flag("storageBuffer16BitAccess")))
                    add(DiagRow("synchronization2 (EVA needs it)", yes(o.flag("synchronization2")), good = o.flag("synchronization2")))
                    add(DiagRow("Subgroup size control", yes(o.flag("subgroupSizeControl")), good = o.flag("subgroupSizeControl")))
                    add(DiagRow("Subgroup sizes", "${o.num("minSubgroupSize")}..${o.num("maxSubgroupSize")} (default ${o.num("subgroupSize")})"))
                    add(DiagRow("Cooperative matrix", yes(o.flag("cooperativeMatrix"))))
                    add(DiagRow("Max allocation", mib(o.num("maxMemoryAllocationSize"))))
                    add(DiagRow("Max storage buffer range", mib(o.num("maxStorageBufferRange"))))
                    o["heaps"]?.jsonArray?.forEachIndexed { h, heap ->
                        val ho = heap.jsonObject
                        add(DiagRow("Heap $h${if (ho.flag("deviceLocal")) " (device local)" else ""}", mib(ho.num("size"))))
                    }
                })
            }
            val vai = runCatching { parse(VaiNative.vaiDeviceInfo()) }
            out += DiagSection("vAi device", buildList {
                vai.onSuccess { o ->
                    add(DiagRow("Vendor / device id", "0x%04x / 0x%04x".format(o.num("vendorId"), o.num("deviceId"))))
                    add(DiagRow("Driver id", o.num("driverId").toString()))
                    add(DiagRow("Subgroups", "${o.num("minSubgroupSize")}..${o.num("maxSubgroupSize")}"))
                    add(DiagRow("Subgroup arithmetic", yes(o.flag("subgroupArithmetic"))))
                    add(DiagRow("Cooperative matrix (vAi)", yes(o.flag("cooperativeMatrix"))))
                }.onFailure { add(DiagRow("Error", it.message ?: it.toString(), good = false)) }
            })
            val mem = parse(VaiNative.processMemory())
            out += DiagSection("Process memory", listOf(
                DiagRow("Resident", mib((mem.dbl("residentMiB") * 1048576).toLong())),
                DiagRow("Peak resident", mib((mem.dbl("peakMiB") * 1048576).toLong())),
                DiagRow("Footprint (macOS phys_footprint; Android PSS)", mib((mem.dbl("footprintMiB") * 1048576).toLong())),
            ))
        }

        out += DiagSection("System", systemRows())
        return out
    }

    private fun yes(b: Boolean) = if (b) "yes" else "no"

    companion object {
        fun parse(json: String): JsonObject = Json.parseToJsonElement(json).jsonObject
        private fun JsonObject.str(k: String) = (this[k] as? JsonPrimitive)?.content ?: ""
        private fun JsonObject.num(k: String) = (this[k] as? JsonPrimitive)?.longOrNull ?: 0L
        private fun JsonObject.dbl(k: String) = (this[k] as? JsonPrimitive)?.content?.toDoubleOrNull() ?: 0.0
        private fun JsonObject.flag(k: String) = (this[k] as? JsonPrimitive)?.booleanOrNull ?: false
    }
}
