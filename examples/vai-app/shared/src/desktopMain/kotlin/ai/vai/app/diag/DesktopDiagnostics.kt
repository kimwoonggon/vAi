/*=============================================================================
  Written by   (contributor)
  Diagnostics  The desktop's: NativeDiagnostics plus the JVM's view of the Mac.
=============================================================================*/

package ai.vai.app.diag

import ai.vai.app.ui.mib
import kotlinx.serialization.json.JsonObject
import java.lang.management.ManagementFactory

class DesktopDiagnostics : NativeDiagnostics() {
    override fun systemRows(): List<DiagRow> {
        val rt = Runtime.getRuntime()
        val os = ManagementFactory.getOperatingSystemMXBean()
        val total = (os as? com.sun.management.OperatingSystemMXBean)?.totalMemorySize ?: -1L
        return listOf(
            DiagRow("OS", "${System.getProperty("os.name")} ${System.getProperty("os.version")} (${System.getProperty("os.arch")})"),
            DiagRow("Physical memory", mib(total)),
            DiagRow("CPU cores", rt.availableProcessors().toString()),
            DiagRow("JVM", "${System.getProperty("java.vm.name")} ${System.getProperty("java.version")}"),
            DiagRow("JVM heap used / max", "${mib(rt.totalMemory() - rt.freeMemory())} / ${mib(rt.maxMemory())}"),
        )
    }

    companion object {
        fun parse(json: String): JsonObject = NativeDiagnostics.parse(json)
    }
}
