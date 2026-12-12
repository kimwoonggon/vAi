/*=============================================================================
  Written by   (contributor)
  3D           ObjectTo3d on vAi's two SAM 3D programs, run as processes:
               sam3d-preprocess-run (MoGe + the official crop/resize) then
               sam3d-objects-run (condition, geometry, texture, Gaussians).
               Their stdout ([vai3d] lines) drives the progress. Used where
               the programs ship with the app (Android: nativeLibraryDir).
=============================================================================*/

package ai.vai.app.object3d

import java.io.File

class Sam3dProcessBackend(
    private val preprocess: File,
    private val objects: File,
    private val ckpt: File,
    private val mogeCkpt: File,
    override val name: String = "SAM 3D Objects · vAi",
    override val labelKey: String = "obj3d.backend.vai",
    /** Where to say the weights go when they are missing. */
    private val weightsHint: String = "",
    /** The app's fast schedule: geometry shortcut, 4 steps; texture 12 steps. */
    private val ssSteps: Int = 4,
    private val slatSteps: Int = 12,
) : ObjectTo3d {

    override val unavailableReason: String?
        get() {
            val missing = buildList {
                if (!preprocess.isFile) add("sam3d-preprocess-run ($preprocess)")
                if (!objects.isFile) add("sam3d-objects-run ($objects)")
                if (!File(ckpt, "ss_generator.safetensors").isFile) add("SAM 3D weights ($ckpt)")
                if (!File(mogeCkpt, "model.safetensors").isFile) add("MoGe weights ($mogeCkpt)")
            }
            return if (missing.isEmpty()) null else "SAM 3D not set up: " + missing.joinToString(", ") +
                (if (weightsHint.isNotEmpty()) " — $weightsHint" else "")
        }

    override val supportsFast: Boolean get() = true

    /**
     * The texture flow's fast mode (sam3d-objects-run --fast texture): 5 of its 12 steps reuse the
     * network's output; renders within ~45 dB PSNR of the full run, texture ~30-40 % faster.
     */
    @Volatile override var fast: Boolean = true

    @Volatile private var process: Process? = null
    @Volatile private var cancelled = false

    override fun run(rgbaPng: String, workDir: String, onProgress: (Obj3dProgress) -> Unit, onLog: (String) -> Unit): Obj3dResult {
        unavailableReason?.let { throw IllegalStateException(it) }
        cancelled = false
        val out = File(workDir).apply { mkdirs() }
        val pre = File(out, "input").apply { mkdirs() }
        var ply: String? = null
        var done: String? = null
        var failure: String? = null
        File(out, "job.log").bufferedWriter().use { log ->
            fun exec(cmd: List<String>): Int {
                if (cancelled) throw Obj3dCancelled()
                log.write(cmd.joinToString(" ") + "\n"); log.flush()
                val p = ProcessBuilder(cmd).redirectErrorStream(true).directory(out).start()
                process = p
                // Its CPU and memory are the app's in the resource monitor.
                val pid = ai.vai.app.monitor.ChildProcesses.track(p)
                val code = try {
                    if (cancelled) p.destroy()
                    p.outputStream.close()   // the vAi tools ask for a GPU on stdin when there are several
                    // Cancel destroys the process: its closed output is a cancel, not a failure.
                    try { p.inputStream.bufferedReader().useLines { lines ->
                        for (line in lines) {
                            log.write(line); log.write("\n"); log.flush()
                            if (line.isNotBlank()) onLog(line.take(300))
                            when (val e = Sam3dLog.parse(line)) {
                                is Sam3dLog.Progress -> onProgress(e.progress)
                                is Sam3dLog.Ply -> ply = e.path
                                is Sam3dLog.Done -> done = e.json
                                is Sam3dLog.Error -> failure = e.message
                                null -> {}
                            }
                        }
                    } } catch (e: java.io.IOException) { if (cancelled) throw Obj3dCancelled() else throw e }
                    p.waitFor()
                } finally { ai.vai.app.monitor.ChildProcesses.forget(pid) }
                process = null
                if (cancelled) throw Obj3dCancelled()
                return code
            }
            onProgress(Obj3dProgress(Obj3dStage.Load))
            val code1 = exec(listOf(preprocess.path, "--image", rgbaPng, "--out", pre.path, "--moge-ckpt", mogeCkpt.path, "--fp16"))
            if (code1 != 0 || !File(pre, "02_ss_input.safetensors").isFile)
                throw RuntimeException(failure ?: "SAM 3D preprocessing failed (exit $code1); log ${File(out, "job.log")}")
            val code2 = exec(listOf(
                objects.path, "--input", pre.path, "--out", out.path, "--ckpt", ckpt.path,
                "--ss-steps", "$ssSteps", "--slat-steps", "$slatSteps", "--ss-shortcut",
            ) + (if (fast) listOf("--fast", "texture") else emptyList()))
            val path = ply?.let { if (File(it).isAbsolute) it else File(out, it).path }
            if (code2 != 0 || path == null || !File(path).isFile)
                throw RuntimeException(failure ?: "SAM 3D (vAi) failed (exit $code2); log ${File(out, "job.log")}")
            ply = path
        }
        val info = done ?: "{}"
        val gaussians = Regex("\"gaussians\":\\s*(\\d+)").find(info)?.groupValues?.get(1)?.toInt() ?: 0
        val seconds = Regex("\"total_seconds\":\\s*([0-9.]+)").find(info)?.groupValues?.get(1)?.toDouble() ?: 0.0
        return Obj3dResult(ply!!, gaussians, seconds, info)
    }

    override fun cancel() {
        cancelled = true
        process?.destroy()
    }
}
