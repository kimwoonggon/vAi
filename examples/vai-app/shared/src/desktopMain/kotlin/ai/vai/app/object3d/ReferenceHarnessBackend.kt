/*=============================================================================
  Written by   (contributor)
  3D           ObjectTo3d, interim: SAM 3D Objects' official PyTorch code on
               the Mac CPU, run by tools/sam3d_reference_job.py through the
               reference harness (feat/sam3d-port's reference/ folder, used as
               a library, unmodified) in a subprocess. Slow (tens of minutes
               at 25 + 25 steps); it is replaced by the vAi port when that is
               ready (the UI labels it as interim).

  Quality      fast (default): geometry in the checkpoint's shortcut mode,
               4 steps, then 12 texture steps; about 4x faster than official
               (shoe sweep: texture 12 vs 25 = 39.9 dB PSNR; the shortcut
               geometry is a different but plausible shape).
               official: 25 CFG geometry steps + 25 texture steps.
               vai.sam3d.steps, when set, forces official mode with N + N.

  Settings     the first found of: system property, environment variable,
               <VAI_APP_HOME>/sam3d.properties (key = the property's suffix),
               then the default:
                 vai.sam3d.python     VAI_SAM3D_PYTHON     ~/vai/.sam3d-venv/bin/python
                 vai.sam3d.reference  VAI_SAM3D_REFERENCE  ~/vai-sam3d/models/experimental/sam3d_objects/reference
                 vai.sam3d.ckpt       VAI_SAM3D_CKPT       the HF cache's facebook/sam-3d-objects snapshot
                 vai.sam3d.dinov2     VAI_SAM3D_DINOV2     (required) a facebookresearch/dinov2 clone
                 vai.sam3d.official   VAI_SAM3D_OFFICIAL   (required) the official repo root
                 vai.sam3d.job        VAI_SAM3D_JOB        tools/sam3d_reference_job.py found from the
                                                           working folder upwards
                 vai.sam3d.quality    VAI_SAM3D_QUALITY    fast | official   (fast)
                 vai.sam3d.steps      VAI_SAM3D_STEPS      unset (official mode, N both flows)
                 vai.sam3d.threads    VAI_SAM3D_THREADS    cores - 2
=============================================================================*/

package ai.vai.app.object3d

import java.io.File
import java.util.Properties
import java.util.concurrent.TimeUnit

class ReferenceHarnessBackend(private val home: File, private val env: (String) -> String? = System::getenv) : ObjectTo3d {
    override val name = "SAM 3D Objects · PyTorch CPU reference"
    override val labelKey = "obj3d.backend.reference"

    private val props: Properties by lazy {
        Properties().apply { File(home, "sam3d.properties").takeIf { it.isFile }?.reader()?.use { load(it) } }
    }

    internal fun setting(key: String): String? =
        System.getProperty("vai.sam3d.$key")?.takeIf { it.isNotBlank() }
            ?: env("VAI_SAM3D_" + key.uppercase())?.takeIf { it.isNotBlank() }
            ?: props.getProperty(key)?.takeIf { it.isNotBlank() }

    private val userHome = File(System.getProperty("user.home"))

    val python: File get() = File(setting("python") ?: File(userHome, "vai/.sam3d-venv/bin/python").path)
    val reference: File get() = File(setting("reference") ?: File(userHome, "vai-sam3d/models/experimental/sam3d_objects/reference").path)
    val ckpt: File? get() = setting("ckpt")?.let(::File) ?: File(userHome, ".cache/huggingface/hub/models--facebook--sam-3d-objects/snapshots")
        .listFiles()?.map { File(it, "checkpoints") }?.firstOrNull { File(it, "pipeline.yaml").isFile }
    val dinov2: File? get() = setting("dinov2")?.let(::File)
    val official: File? get() = setting("official")?.let(::File)
    val jobScript: File? get() = setting("job")?.let(::File) ?: findUp("tools/sam3d_reference_job.py")
    /** Geometry steps, whether they run in shortcut mode, texture steps. */
    data class Schedule(val ssSteps: Int, val shortcut: Boolean, val slatSteps: Int)

    val schedule: Schedule get() {
        setting("steps")?.toIntOrNull()?.coerceIn(1, 50)?.let { return Schedule(it, false, it) }
        return if (setting("quality")?.trim()?.lowercase() == "official") Schedule(25, false, 25)
        else Schedule(FAST_SS_STEPS, true, FAST_SLAT_STEPS)
    }
    val threads: Int get() = setting("threads")?.toIntOrNull() ?: (Runtime.getRuntime().availableProcessors() - 2).coerceAtLeast(2)

    internal fun findUp(rel: String): File? {
        var dir: File? = File(System.getProperty("user.dir")).absoluteFile
        while (dir != null) {
            for (candidate in listOf(File(dir, rel), File(dir, "examples/vai-app/$rel"))) if (candidate.isFile) return candidate
            dir = dir.parentFile
        }
        return null
    }

    override val unavailableReason: String?
        get() {
            val missing = buildList {
                if (!python.canExecute()) add("python ($python)")
                if (!File(reference, "cpu_shim.py").isFile) add("reference harness ($reference)")
                if (ckpt == null) add("checkpoints (VAI_SAM3D_CKPT)")
                if (dinov2?.isDirectory != true) add("DINOv2 clone (VAI_SAM3D_DINOV2)")
                if (official?.isDirectory != true) add("official repo (VAI_SAM3D_OFFICIAL)")
                if (jobScript == null) add("tools/sam3d_reference_job.py (VAI_SAM3D_JOB)")
            }
            return if (missing.isEmpty()) null else "SAM 3D reference not set up: " + missing.joinToString(", ") +
                " — see ${File(home, "sam3d.properties")}"
        }

    @Volatile private var process: Process? = null
    @Volatile private var cancelled = false

    override fun run(rgbaPng: String, workDir: String, onProgress: (Obj3dProgress) -> Unit, onLog: (String) -> Unit): Obj3dResult {
        unavailableReason?.let { throw IllegalStateException(it) }
        cancelled = false
        val out = File(workDir)
        val sched = schedule
        val cmd = listOf(
            python.path, "-u", jobScript!!.path,
            "--input", rgbaPng, "--out", out.path,
            "--reference", reference.path, "--ckpt", ckpt!!.path,
            "--dinov2", dinov2!!.path, "--official", official!!.path,
            "--workspace", File(home, "sam3d-workspace").path,
            "--ss-steps", "${sched.ssSteps}", "--slat-steps", "${sched.slatSteps}", "--threads", "$threads",
        ) + (if (sched.shortcut) listOf("--ss-shortcut") else emptyList())
        val pb = ProcessBuilder(cmd).redirectErrorStream(true).directory(out)
        pb.environment()["PYTHONUNBUFFERED"] = "1"
        pb.environment().remove("PYTHONPATH")
        val p = pb.start()
        process = p
        if (cancelled) p.destroyForcibly()
        var ply: String? = null
        var done: String? = null
        var failure: String? = null
        File(out, "job.log").bufferedWriter().use { log ->
            log.write(cmd.joinToString(" ") + "\n")
            p.inputStream.bufferedReader().useLines { lines ->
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
            }
        }
        val code = p.waitFor()
        process = null
        if (cancelled) throw Obj3dCancelled()
        val path = ply
        if (code != 0 || path == null || !File(path).isFile)
            throw RuntimeException(failure ?: "SAM 3D job failed (exit $code); log ${File(out, "job.log")}")
        val info = done ?: "{}"
        val gaussians = Regex("\"gaussians\":\\s*(\\d+)").find(info)?.groupValues?.get(1)?.toInt() ?: 0
        val seconds = Regex("\"total_seconds\":\\s*([0-9.]+)").find(info)?.groupValues?.get(1)?.toDouble() ?: 0.0
        return Obj3dResult(path, gaussians, seconds, info)
    }

    override fun cancel() {
        cancelled = true
        val p = process ?: return
        p.descendants().forEach { it.destroyForcibly() }
        p.destroy()
        if (!p.waitFor(3, TimeUnit.SECONDS)) p.destroyForcibly()
    }

    companion object {
        const val FAST_SS_STEPS = 4
        const val FAST_SLAT_STEPS = 12
    }
}
