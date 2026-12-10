/*=============================================================================
  Written by   (contributor)
  3D           ObjectTo3d on vAi: the whole of SAM 3D Objects runs in vAi on
               the GPU (feat/sam3d-port). sam3d-preprocess-run makes MoGe's
               pointmap and the official crop/resize (~4 s); sam3d-objects-run
               does condition, geometry, texture and the Gaussian decoder.
               When the vAi front end or MoGe's weights are missing, the
               PyTorch front end (tools/sam3d_preprocess_job.py) is used.

  Settings     as ReferenceHarnessBackend (python, reference, ckpt, dinov2,
               official, quality, steps, threads), plus:
                 vai.sam3d.run        VAI_SAM3D_RUN        ~/vai-sam3d-port/build-release/bin/sam3d-objects-run
                 vai.sam3d.vaiCkpt    VAI_SAM3D_VAICKPT    <run's repo>/data/ckpts/sam3d-objects
                 vai.sam3d.prerun     VAI_SAM3D_PRERUN     sam3d-preprocess-run next to run
                 vai.sam3d.mogeCkpt   VAI_SAM3D_MOGECKPT   <run's repo>/data/ckpts/moge-vitl
                 vai.sam3d.preprocess VAI_SAM3D_PREPROCESS tools/sam3d_preprocess_job.py found upwards (fallback)
=============================================================================*/

package ai.vai.app.object3d

import java.io.File
import java.util.concurrent.TimeUnit

class VaiSam3dBackend(private val home: File, env: (String) -> String? = System::getenv) : ObjectTo3d {
    private val ref = ReferenceHarnessBackend(home, env)
    override val name = "SAM 3D Objects · vAi"
    override val labelKey get() = if (vaiFrontEnd) "obj3d.backend.vai" else "obj3d.backend.vaiTorchFront"

    private val userHome = File(System.getProperty("user.home"))
    val runBinary: File get() = File(ref.setting("run") ?: File(userHome, "vai-sam3d-port/build-release/bin/sam3d-objects-run").path)
    /** <repo>/build-release/bin/sam3d-objects-run -> <repo>. */
    private val repo: File? get() = runBinary.absoluteFile.parentFile?.parentFile?.parentFile
    val vaiCkpt: File? get() = ref.setting("vaiCkpt")?.let(::File) ?: repo?.let { File(it, "data/ckpts/sam3d-objects") }
    val preprocessScript: File? get() = ref.setting("preprocess")?.let(::File) ?: ref.findUp("tools/sam3d_preprocess_job.py")
    val preprocessBinary: File get() = ref.setting("prerun")?.let(::File) ?: File(runBinary.absoluteFile.parentFile, "sam3d-preprocess-run")
    val mogeCkpt: File? get() = ref.setting("mogeCkpt")?.let(::File) ?: repo?.let { File(it, "data/ckpts/moge-vitl") }

    /** True when the front end runs in vAi too (no PyTorch at all). */
    val vaiFrontEnd: Boolean get() = preprocessBinary.canExecute() && mogeCkpt?.isDirectory == true

    /** True when the vAi binary and its weights are there (the app then prefers this backend). */
    val installed: Boolean get() = runBinary.canExecute() && vaiCkpt?.isDirectory == true

    override val unavailableReason: String?
        get() {
            val missing = buildList {
                if (!runBinary.canExecute()) add("vAi sam3d-objects-run ($runBinary)")
                if (vaiCkpt?.isDirectory != true) add("vAi weights ($vaiCkpt)")
                if (vaiFrontEnd) return@buildList
                if (preprocessScript == null) add("tools/sam3d_preprocess_job.py or vAi sam3d-preprocess-run + MoGe weights ($mogeCkpt)")
                if (!ref.python.canExecute()) add("python (${ref.python})")
                if (!File(ref.reference, "cpu_shim.py").isFile) add("reference harness (${ref.reference})")
                if (ref.ckpt == null) add("checkpoints (VAI_SAM3D_CKPT)")
                if (ref.dinov2?.isDirectory != true) add("DINOv2 clone (VAI_SAM3D_DINOV2)")
                if (ref.official?.isDirectory != true) add("official repo (VAI_SAM3D_OFFICIAL)")
            }
            return if (missing.isEmpty()) null else "SAM 3D (vAi) not set up: " + missing.joinToString(", ") +
                " — see ${File(home, "sam3d.properties")}"
        }

    override val supportsFast: Boolean get() = true

    /** The texture flow's fast mode (sam3d-objects-run --fast texture), as on Android. */
    @Volatile override var fast: Boolean = true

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
            val code1 = if (vaiFrontEnd) exec(listOf(
                preprocessBinary.path, "--image", rgbaPng, "--out", pre.path, "--moge-ckpt", mogeCkpt!!.path,
            ), repo ?: out) else exec(listOf(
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
            ) + (if (sched.shortcut) listOf("--ss-shortcut") else emptyList())
              + (if (fast) listOf("--fast", "texture") else emptyList()), repo ?: out)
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
