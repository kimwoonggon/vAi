/*=============================================================================
  Written by   (contributor)
  3D           ObjectTo3d on vAi: SAM 3D Objects' condition encoder, geometry
               and texture flows and Gaussian decoder run in vAi on the GPU
               (sam3d-objects-run, feat/sam3d-port). Only the front end is
               still PyTorch CPU: MoGe's pointmap and the official crop/resize
               (tools/sam3d_preprocess_job.py, ~10 s), until the vAi MoGe port
               lands.

  Settings     as ReferenceHarnessBackend (python, reference, ckpt, dinov2,
               official, quality, steps, threads), plus:
                 vai.sam3d.run        VAI_SAM3D_RUN        ~/vai-sam3d-port/build-release/bin/sam3d-objects-run
                 vai.sam3d.vaiCkpt    VAI_SAM3D_VAICKPT    <run's repo>/data/ckpts/sam3d-objects
                 vai.sam3d.preprocess VAI_SAM3D_PREPROCESS tools/sam3d_preprocess_job.py found upwards
=============================================================================*/

package ai.vai.app.object3d

import java.io.File
import java.util.concurrent.TimeUnit

class VaiSam3dBackend(private val home: File, env: (String) -> String? = System::getenv) : ObjectTo3d {
    private val ref = ReferenceHarnessBackend(home, env)
    override val name = "SAM 3D Objects · vAi"
    override val labelKey = "obj3d.backend.vai"

    private val userHome = File(System.getProperty("user.home"))
    val runBinary: File get() = File(ref.setting("run") ?: File(userHome, "vai-sam3d-port/build-release/bin/sam3d-objects-run").path)
    /** <repo>/build-release/bin/sam3d-objects-run -> <repo>. */
    private val repo: File? get() = runBinary.absoluteFile.parentFile?.parentFile?.parentFile
    val vaiCkpt: File? get() = ref.setting("vaiCkpt")?.let(::File) ?: repo?.let { File(it, "data/ckpts/sam3d-objects") }
    val preprocessScript: File? get() = ref.setting("preprocess")?.let(::File) ?: ref.findUp("tools/sam3d_preprocess_job.py")

    /** True when the vAi binary and its weights are there (the app then prefers this backend). */
    val installed: Boolean get() = runBinary.canExecute() && vaiCkpt?.isDirectory == true

    override val unavailableReason: String?
        get() {
            val missing = buildList {
                if (!runBinary.canExecute()) add("vAi sam3d-objects-run ($runBinary)")
                if (vaiCkpt?.isDirectory != true) add("vAi weights ($vaiCkpt)")
                if (preprocessScript == null) add("tools/sam3d_preprocess_job.py")
                if (!ref.python.canExecute()) add("python (${ref.python})")
                if (!File(ref.reference, "cpu_shim.py").isFile) add("reference harness (${ref.reference})")
                if (ref.ckpt == null) add("checkpoints (VAI_SAM3D_CKPT)")
                if (ref.dinov2?.isDirectory != true) add("DINOv2 clone (VAI_SAM3D_DINOV2)")
                if (ref.official?.isDirectory != true) add("official repo (VAI_SAM3D_OFFICIAL)")
            }
            return if (missing.isEmpty()) null else "SAM 3D (vAi) not set up: " + missing.joinToString(", ") +
                " — see ${File(home, "sam3d.properties")}"
        }

    @Volatile private var process: Process? = null
    @Volatile private var cancelled = false

    override fun run(rgbaPng: String, workDir: String, onProgress: (Obj3dProgress) -> Unit, onLog: (String) -> Unit): Obj3dResult {
        unavailableReason?.let { throw IllegalStateException(it) }
        cancelled = false
        val out = File(workDir).apply { mkdirs() }
        val pre = File(out, "input").apply { mkdirs() }
        val sched = ref.schedule
        var ply: String? = null
        var done: String? = null
        var failure: String? = null
        File(out, "job.log").bufferedWriter().use { log ->
            fun exec(cmd: List<String>, dir: File): Int {
                if (cancelled) throw Obj3dCancelled()
                log.write(cmd.joinToString(" ") + "\n"); log.flush()
                val pb = ProcessBuilder(cmd).redirectErrorStream(true).directory(dir)
                pb.environment()["PYTHONUNBUFFERED"] = "1"
                pb.environment().remove("PYTHONPATH")
                val p = pb.start()
                process = p
                if (cancelled) p.destroyForcibly()
                p.outputStream.close()   // the vAi tools ask for a GPU on stdin when there are several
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
                val code = p.waitFor()
                process = null
                if (cancelled) throw Obj3dCancelled()
                return code
            }
            onProgress(Obj3dProgress(Obj3dStage.Load))
            val code1 = exec(listOf(
                ref.python.path, "-I", "-u", preprocessScript!!.path,
                "--input", rgbaPng, "--out", pre.path,
                "--reference", ref.reference.path, "--ckpt", ref.ckpt!!.path,
                "--dinov2", ref.dinov2!!.path, "--official", ref.official!!.path,
                "--workspace", File(home, "sam3d-workspace").path, "--threads", "${ref.threads}",
            ), out)
            if (code1 != 0 || !File(pre, "02_ss_input.safetensors").isFile)
                throw RuntimeException(failure ?: "SAM 3D preprocessing failed (exit $code1); log ${File(out, "job.log")}")
            val code2 = exec(listOf(
                runBinary.path, "--input", pre.path, "--out", out.path, "--ckpt", vaiCkpt!!.path,
                "--ss-steps", "${sched.ssSteps}", "--slat-steps", "${sched.slatSteps}",
            ) + (if (sched.shortcut) listOf("--ss-shortcut") else emptyList()), repo ?: out)
            val path = ply
            if (code2 != 0 || path == null || !File(path).isFile)
                throw RuntimeException(failure ?: "SAM 3D (vAi) failed (exit $code2); log ${File(out, "job.log")}")
        }
        val info = done ?: "{}"
        val gaussians = Regex("\"gaussians\":\\s*(\\d+)").find(info)?.groupValues?.get(1)?.toInt() ?: 0
        val seconds = Regex("\"total_seconds\":\\s*([0-9.]+)").find(info)?.groupValues?.get(1)?.toDouble() ?: 0.0
        return Obj3dResult(ply!!, gaussians, seconds, info)
    }

    override fun cancel() {
        cancelled = true
        val p = process ?: return
        p.descendants().forEach { it.destroyForcibly() }
        p.destroy()
        if (!p.waitFor(3, TimeUnit.SECONDS)) p.destroyForcibly()
    }
}
