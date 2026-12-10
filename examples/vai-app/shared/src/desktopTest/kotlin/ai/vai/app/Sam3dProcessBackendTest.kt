/*=============================================================================
  Written by   (contributor)
  Test         Sam3dProcessBackend's command lines, with two stand-in scripts
               for the vAi programs: the fast texture flow by default, every
               step when fast is off.
=============================================================================*/

package ai.vai.app

import ai.vai.app.object3d.Sam3dProcessBackend
import java.io.File
import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class Sam3dProcessBackendTest {
    private fun script(f: File, body: String) = f.apply { writeText("#!/bin/sh\n$body\n"); setExecutable(true) }

    private fun backend(dir: File): Pair<Sam3dProcessBackend, File> {
        val args = File(dir, "args.txt")
        // The preprocess stand-in writes its one output; the objects stand-in records its arguments.
        val pre = script(File(dir, "pre.sh"), "while [ \$# -gt 0 ]; do [ \"\$1\" = --out ] && touch \"\$2/02_ss_input.safetensors\"; shift; done")
        val obj = script(File(dir, "obj.sh"), "echo \"\$@\" > ${args.path}\nprintf 'ply' > ${dir.path}/object.ply\necho '[vai3d] ply ${dir.path}/object.ply'")
        val ckpt = File(dir, "ckpt").apply { mkdirs(); File(this, "ss_generator.safetensors").writeText("") }
        val moge = File(dir, "moge").apply { mkdirs(); File(this, "model.safetensors").writeText("") }
        return Sam3dProcessBackend(pre, obj, ckpt, moge) to args
    }

    @Test
    fun fastTextureByDefaultAndEveryStepWhenOff() {
        val dir = File(TestEnv.resultDir, "sam3d-process-backend").apply { deleteRecursively(); mkdirs() }
        val (b, args) = backend(dir)
        val png = File(dir, "in.png").apply { writeText("") }
        assertTrue(b.supportsFast && b.fast)
        b.run(png.path, File(dir, "job1").path, {})
        assertTrue("--fast texture" in args.readText(), args.readText())
        b.fast = false
        b.run(png.path, File(dir, "job2").path, {})
        assertFalse("--fast" in args.readText(), args.readText())
    }
}
