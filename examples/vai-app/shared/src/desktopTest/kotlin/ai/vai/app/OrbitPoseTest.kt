/*=============================================================================
  Written by   (contributor)
  Test         The viewer's pose basis: with a SAM 3D job's pose, the first
               view is the photo's camera (OpenCV axes, F R^T on the object's
               points), the turn stays about the photo's vertical, and a
               result.json's pose is read.
=============================================================================*/

package ai.vai.app

import ai.vai.app.object3d.OrbitCamera
import ai.vai.app.object3d.SplatBounds
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class OrbitPoseTest {
    // The person job's pose (w, x, y, z), and the dog's.
    private val person = floatArrayOf(0.388763f, 0.274597f, 0.594393f, 0.648196f)
    private val dog = floatArrayOf(0.0256388f, -0.00830352f, 0.755892f, 0.654142f)
    private val box = SplatBounds(1000, floatArrayOf(-0.4f, -0.4f, -0.4f), floatArrayOf(0.4f, 0.4f, 0.4f), floatArrayOf(0f, 0f, 0f), 0.7f)

    private fun rot(q: FloatArray): FloatArray {
        val n = sqrt(q.sumOf { (it * it).toDouble() }).toFloat()
        val w = q[0] / n; val x = q[1] / n; val y = q[2] / n; val z = q[3] / n
        return floatArrayOf(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
    }

    @Test
    fun theFirstViewIsThePhotosCamera() {
        for (q in listOf(person, dog)) {
            val cam = OrbitCamera.framing(box, OrbitCamera.poseBasis(q)).copy(pitchDeg = 0f)
            val m = cam.matrix(100, 100)
            val r = rot(q)
            // F R^T: row i of R^T is column i of R; F flips rows 0 and 1.
            for (i in 0 until 3) for (j in 0 until 3) {
                val want = (if (i < 2) -1f else 1f) * r[3 * j + i]
                assertTrue(abs(m[4 * i + j] - want) < 1e-5f, "row $i col $j: ${m[4 * i + j]} vs $want")
            }
        }
    }

    @Test
    fun aTurnKeepsThePhotosVertical() {
        val q = person
        val r = rot(q)
        // The photo's up (OpenCV -y) in object coordinates: (F R^T)^T (0, -1, 0) = R F (0, -1, 0) = R (0, 1, 0).
        val upObj = floatArrayOf(r[1], r[4], r[7])
        var cam = OrbitCamera.framing(box, OrbitCamera.poseBasis(q)).copy(pitchDeg = 0f)
        repeat(8) {
            cam = cam.copy(yawDeg = cam.yawDeg + 45f)
            val m = cam.matrix(100, 100)
            // The camera's down row applied to the object's up: -1 (straight up on screen) at every yaw.
            val d = m[4] * upObj[0] + m[5] * upObj[1] + m[6] * upObj[2]
            assertTrue(abs(d + 1f) < 1e-4f, "yaw ${cam.yawDeg}: up maps to $d")
        }
    }

    @Test
    fun readsThePoseOfAResultJson() {
        val json = """{"ply": "/x/object.ply", "gaussians": 241280, "voxels": 7540, "pose": {"translation": [-0.55, -0.02, 2.03], """ +
            """"rotation": [0.388763, 0.274597, 0.594393, 0.648196], "scale": [0.85, 0.85, 0.85]}, "backend": "vAi"}"""
        val q = assertNotNull(OrbitCamera.poseRotation(json))
        assertEquals(0.594393f, q[2])
        assertEquals(null, OrbitCamera.poseRotation("""{"ply": "a"}"""))
        // No pose: the object's own frame, as before.
        assertEquals(null, OrbitCamera.framing(box).basis)
        assertEquals(OrbitCamera.DEFAULT_YAW, OrbitCamera.framing(box).reset().yawDeg)
    }
}
