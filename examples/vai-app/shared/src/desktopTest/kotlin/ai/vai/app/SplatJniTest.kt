/*=============================================================================
  Written by   (contributor)
  Test         vAi's splat renderer through JNI (libvai_app): a synthetic
               3DGS PLY written here, loaded, framed and drawn on the three
               backgrounds; a turned camera draws another image; a new size
               rebuilds; the raw-array loader matches the PLY one.
               -Pvai.splatPly=FILE also writes 8 orbit views of that PLY to
               <resultDir>/splat-orbit/ (to check a real object's up axis).
=============================================================================*/

package ai.vai.app

import ai.vai.app.engine.VaiNative
import ai.vai.app.object3d.NativeSplatRenderer
import ai.vai.app.object3d.OrbitCamera
import ai.vai.app.object3d.SplatBackground
import org.junit.Assume.assumeTrue
import java.awt.image.BufferedImage
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.imageio.ImageIO
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** A red sphere of [n] small Gaussians at (1, 2, 3), radius 0.5: the arrays and a PLY of them. */
class SyntheticCloud(val n: Int = 4000, seed: Int = 1) {
    val means = FloatArray(n * 3); val scales = FloatArray(n * 3); val quats = FloatArray(n * 4)
    val opacities = FloatArray(n); val colors = FloatArray(n * 3)

    init {
        val r = java.util.Random(seed.toLong())
        for (i in 0 until n) {
            var x: Double; var y: Double; var z: Double; var l: Double
            do { x = r.nextGaussian(); y = r.nextGaussian(); z = r.nextGaussian(); l = Math.sqrt(x * x + y * y + z * z) } while (l < 1e-6)
            means[3 * i] = (1 + 0.5 * x / l).toFloat(); means[3 * i + 1] = (2 + 0.5 * y / l).toFloat(); means[3 * i + 2] = (3 + 0.5 * z / l).toFloat()
            for (k in 0..2) scales[3 * i + k] = Math.log(0.03).toFloat()
            quats[4 * i] = 1f
            opacities[i] = 4f
            // SH degree 0: rgb = 0.5 + C0 * f_dc; red on top (z > 3), blue below.
            val top = means[3 * i + 2] > 3f
            colors[3 * i] = if (top) 1.7f else -1.7f; colors[3 * i + 1] = -1.7f; colors[3 * i + 2] = if (top) -1.7f else 1.7f
        }
    }

    fun writePly(f: File) {
        val names = listOf("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")
        val header = "ply\nformat binary_little_endian 1.0\nelement vertex $n\n" + names.joinToString("") { "property float $it\n" } + "end_header\n"
        val b = ByteBuffer.allocate(n * names.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until n) {
            for (k in 0..2) b.putFloat(means[3 * i + k]); repeat(3) { b.putFloat(0f) }
            for (k in 0..2) b.putFloat(colors[3 * i + k]); b.putFloat(opacities[i])
            for (k in 0..2) b.putFloat(scales[3 * i + k]); for (k in 0..3) b.putFloat(quats[4 * i + k])
        }
        f.outputStream().use { it.write(header.toByteArray()); it.write(b.array()) }
    }
}

class SplatJniTest {
    private fun need() = assumeTrue("libvai_app not built: ${VaiNative.loadError}", VaiNative.available)

    private fun rgb(p: Int) = Triple((p shr 16) and 255, (p shr 8) and 255, p and 255)

    @Test
    fun synthetic() {
        need()
        val cloud = SyntheticCloud()
        val ply = File.createTempFile("synthetic", ".ply").apply { deleteOnExit() }
        cloud.writePly(ply)
        val scene = NativeSplatRenderer.load(ply.path)
        try {
            val b = scene.bounds
            assertEquals(cloud.n, b.count)
            assertEquals(1f, b.center[0], 0.05f); assertEquals(2f, b.center[1], 0.05f); assertEquals(3f, b.center[2], 0.05f)
            assertEquals(0.87f, b.radius, 0.05f)   // half the box's diagonal: sqrt(3) * 0.5

            val cam = OrbitCamera.framing(b)
            val w = 96; val h = 80
            val white = scene.render(cam.matrix(w, h), w, h, SplatBackground.White)
            assertEquals(w * h, white.size)
            assertEquals(Triple(255, 255, 255), rgb(white[0]), "a corner shows the background")
            val (r, _, bl) = rgb(white[(h / 2) * w + w / 2])
            assertTrue(r < 250 || bl < 250, "the centre shows the object")
            // z up: the red half is drawn above the blue half.
            val top = rgb(white[(h / 2 - 12) * w + w / 2]); val bottom = rgb(white[(h / 2 + 12) * w + w / 2])
            assertTrue(top.first > top.third && bottom.third > bottom.first, "red on top, blue below: $top $bottom")
            assertTrue(scene.lastMs > 0.0)

            val black = scene.render(cam.matrix(w, h), w, h, SplatBackground.Black)
            assertEquals(Triple(0, 0, 0), rgb(black[0]))
            val checker = scene.render(cam.matrix(w, h), w, h, SplatBackground.Checker)
            assertTrue(rgb(checker[0]) != rgb(checker[16]), "checker squares alternate")

            // Another view is another image; a new size works (the session is rebuilt).
            val turned = scene.render(cam.drag(0f, 60f, h.toFloat()).matrix(w, h), w, h, SplatBackground.White)
            assertTrue(white.indices.count { white[it] != turned[it] } > 100)
            assertEquals(64 * 64, scene.render(cam.matrix(64, 64), 64, 64, SplatBackground.White).size)

            // The array loader draws the same picture.
            val fromArrays = NativeSplatRenderer.load(cloud.means, cloud.scales, cloud.quats, cloud.opacities, cloud.colors)
            try {
                val same = fromArrays.render(cam.matrix(w, h), w, h, SplatBackground.White)
                val maxDiff = white.indices.maxOf { i -> val a = rgb(white[i]); val c = rgb(same[i]); maxOf(abs(a.first - c.first), abs(a.second - c.second), abs(a.third - c.third)) }
                assertTrue(maxDiff <= 1, "PLY and arrays: max diff $maxDiff")
            } finally { fromArrays.close() }
        } finally { scene.close() }
    }

    @Test
    fun orbitViewsOfAPly() {
        val path = System.getProperty("vai.splatPly")?.takeIf { it.isNotBlank() }
        assumeTrue("-Pvai.splatPly=FILE", path != null)
        need()
        val out = File(System.getProperty("vai.resultDir") ?: "build", "splat-orbit").apply { mkdirs() }
        val scene = NativeSplatRenderer.load(path!!)
        try {
            var cam = OrbitCamera.framing(scene.bounds)
            for (k in 0 until 8) {
                val px = scene.render(cam.matrix(256, 256), 256, 256, SplatBackground.White)
                val img = BufferedImage(256, 256, BufferedImage.TYPE_INT_RGB).apply { setRGB(0, 0, 256, 256, px, 0, 256) }
                ImageIO.write(img, "png", File(out, "view_%02d_yaw%+04d.png".format(k, cam.yawDeg.toInt())))
                cam = cam.copy(yawDeg = cam.yawDeg + 45f)
            }
            val ms = (0 until 30).map { i -> scene.render(cam.copy(yawDeg = i * 7f, pitchDeg = 15f + (i % 5) * 10f).matrix(512, 512), 512, 512, SplatBackground.White); scene.lastMs.also { println("  " + (scene as? ai.vai.app.object3d.NativeSplatRenderer.Stats)?.stats()?.joinToString()) } }
            println("splat orbit: ${scene.bounds.count} Gaussians, 512^2 frames ms ${ms.joinToString { "%.1f".format(it) }} -> $out")
        } finally { scene.close() }
    }
}
