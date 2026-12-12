/*=============================================================================
  Written by   (contributor)
  3D           The viewer's camera: an orbit around the object's centre.
               Drag turns it (yaw about the up axis, pitch kept short of the
               poles), the wheel or a pinch zooms (distance, kept within
               reach), two fingers pan, a double-click or double-tap goes
               back to the first view. [matrix] is the splat
               renderer's 20-float camera: world-to-camera 4x4 row-major in
               OpenCV axes (x right, y down, z forward), then fx, fy, cx, cy.

               SAM 3D Objects' Gaussians are in its canonical object frame,
               z up (the reference harness renders them z-up), so the orbit's
               up axis is z (checked: the harness's shoe stands upright, its
               sole down, in vAi's renders of the official save_ply output).
               That frame is not always upright, though (a dancing person came
               out lying down): with the job's pose, [basis] turns the object
               into the photo's frame first (see [poseBasis]), so the first
               view is the photo's and a turn is about the photo's vertical.
=============================================================================*/

package ai.vai.app.object3d

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

data class OrbitCamera(
    val center: FloatArray,
    val radius: Float,
    val yawDeg: Float = DEFAULT_YAW,
    val pitchDeg: Float = DEFAULT_PITCH,
    /** null: the distance that fits the object ([fitDistance]). */
    val distance: Float? = null,
    val fovYDeg: Float = 40f,
    /** Where [reset] puts the centre back (a two-finger pan moves [center]). */
    val home: FloatArray = center.copyOf(),
    /** Object to orbit space (row-major 3x3, a rotation; z up there); null: the object's own frame. */
    val basis: FloatArray? = null,
    /** The yaw [reset] goes back to (with a [basis]: facing the photo's camera). */
    val homeYawDeg: Float = DEFAULT_YAW,
) {
    val fitDistance: Float get() = 1.05f * radius / sin((fovYDeg / 2f).toRad()).coerceAtLeast(1e-3f)
    val currentDistance: Float get() = distance ?: fitDistance

    /** A drag of (dx, dy) pixels over a view [viewHeight] tall: half a turn across the view's height. */
    fun drag(dx: Float, dy: Float, viewHeight: Float): OrbitCamera {
        val k = 180f / viewHeight.coerceAtLeast(1f)
        return copy(yawDeg = wrap(yawDeg - dx * k), pitchDeg = (pitchDeg + dy * k).coerceIn(-MAX_PITCH, MAX_PITCH))
    }

    /** Wheel notches (positive: away); each 12 % of the distance, within 0.15x - 8x the fitting one. */
    fun zoom(notches: Float): OrbitCamera =
        copy(distance = (currentDistance * exp(0.12f * notches)).coerceIn(fitDistance * 0.15f, fitDistance * 8f))

    /** A pinch: [scale] > 1 spreads the fingers, so the object comes closer (same limits as [zoom]). */
    fun pinch(scale: Float): OrbitCamera =
        copy(distance = (currentDistance / scale.coerceAtLeast(1e-3f)).coerceIn(fitDistance * 0.15f, fitDistance * 8f))

    /**
     * A two-finger pan of (dx, dy) pixels in a view whose shorter side is [viewMin]: the object
     * follows the fingers (the centre moves the other way in the view's plane at its depth).
     */
    fun pan(dx: Float, dy: Float, viewMin: Float): OrbitCamera {
        val eye = eye()
        val forward = normalize(floatArrayOf(center[0] - eye[0], center[1] - eye[1], center[2] - eye[2]))
        val right = normalize(cross(forward, floatArrayOf(0f, 0f, 1f)))
        val down = cross(forward, right)
        val k = 2f * currentDistance * tan((fovYDeg / 2f).toRad()) / viewMin.coerceAtLeast(1f)
        val c = FloatArray(3) { center[it] - k * (right[it] * dx + down[it] * dy) }
        return copy(center = c)
    }

    fun reset(): OrbitCamera = copy(center = home.copyOf(), yawDeg = homeYawDeg, pitchDeg = DEFAULT_PITCH, distance = null)

    fun eye(): FloatArray {
        val y = yawDeg.toRad(); val p = pitchDeg.toRad(); val d = currentDistance
        return floatArrayOf(center[0] + d * cos(p) * cos(y), center[1] + d * cos(p) * sin(y), center[2] + d * sin(p))
    }

    fun matrix(width: Int, height: Int): FloatArray {
        val eye = eye()
        val forward = normalize(floatArrayOf(center[0] - eye[0], center[1] - eye[1], center[2] - eye[2]))
        val right = normalize(cross(forward, floatArrayOf(0f, 0f, 1f)))
        val down = cross(forward, right)
        val m = FloatArray(20)
        val b = basis
        for ((r, row) in listOf(right, down, forward).withIndex()) {
            // The object's points go through the basis first: the row times the basis.
            for (j in 0 until 3) m[4 * r + j] = if (b == null) row[j] else row[0] * b[j] + row[1] * b[3 + j] + row[2] * b[6 + j]
            m[4 * r + 3] = -(row[0] * eye[0] + row[1] * eye[1] + row[2] * eye[2])
        }
        m[15] = 1f
        // The field of view spans the shorter side, so the object fits a portrait phone too (landscape: unchanged).
        val f = 0.5f * minOf(width, height) / tan((fovYDeg / 2f).toRad())
        m[16] = f; m[17] = f; m[18] = width / 2f; m[19] = height / 2f
        return m
    }

    override fun equals(other: Any?) = other is OrbitCamera && center.contentEquals(other.center) && radius == other.radius &&
        yawDeg == other.yawDeg && pitchDeg == other.pitchDeg && distance == other.distance && fovYDeg == other.fovYDeg && home.contentEquals(other.home) &&
        (basis?.contentEquals(other.basis) ?: (other.basis == null)) && homeYawDeg == other.homeYawDeg
    override fun hashCode() = listOf(center.contentHashCode(), radius, yawDeg, pitchDeg, distance, fovYDeg, home.contentHashCode(),
        basis?.contentHashCode(), homeYawDeg).hashCode()

    companion object {
        /**
         * The first view: from +x, a little above. SAM 3D's canonical frame puts the side the
         * photo saw there (checked on the reference harness's shoe: toe left, as photographed).
         */
        const val DEFAULT_YAW = 0f
        const val DEFAULT_PITCH = 15f
        const val MAX_PITCH = 85f

        /** SAM 3D Objects puts its object in [-0.5, 0.5]^3: seen from this far, about the origin. */
        const val SAM3D_DISTANCE = 2.0f

        /**
         * The first framing of [b]: a SAM 3D object (inside the unit cube, a little slack)
         * about the origin at [SAM3D_DISTANCE], like the reference renders; anything else
         * about its box's centre, far enough to fit.
         */
        fun framing(b: SplatBounds, basis: FloatArray? = null): OrbitCamera {
            val unitCube = (0 until 3).all { b.lo[it] >= -0.55f && b.hi[it] <= 0.55f }
            // With a basis the photo's camera is at -y in orbit space (yaw -90).
            val yaw = if (basis != null) PHOTO_YAW else DEFAULT_YAW
            if (unitCube) {
                val r = SAM3D_DISTANCE * sin((40f / 2f).toRad()) / 1.05f   // fitDistance == SAM3D_DISTANCE
                return OrbitCamera(floatArrayOf(0f, 0f, 0f), r, yawDeg = yaw, basis = basis, homeYawDeg = yaw)
            }
            val c = basis?.let { m -> FloatArray(3) { i -> m[3 * i] * b.center[0] + m[3 * i + 1] * b.center[1] + m[3 * i + 2] * b.center[2] } }
                ?: b.center.copyOf()
            return OrbitCamera(c, b.radius.coerceAtLeast(1e-3f), yawDeg = yaw, basis = basis, homeYawDeg = yaw)
        }

        /** The first yaw with a [basis]: the eye at -y, where the photo's camera is. */
        const val PHOTO_YAW = -90f

        /**
         * The basis from a SAM 3D job's pose rotation (w, x, y, z): the object into the photo's
         * camera frame, then into orbit space. The pose puts canonical points p in PyTorch3D's
         * camera axes as R^T p (x left, y up); OpenCV's are x and y flipped (F); orbit space is
         * (x, z, -y) of OpenCV's, so z is up. B = G F R^T. Checked: the posed Gaussians of a
         * dog and a person fall on their photos' masks (IoU 0.77 / 0.72; other conventions 0.2-0.65).
         */
        fun poseBasis(wxyz: FloatArray): FloatArray? {
            if (wxyz.size != 4) return null
            val n = sqrt(wxyz.sumOf { (it * it).toDouble() }).toFloat()
            if (!(n > 1e-6f)) return null
            val w = wxyz[0] / n; val x = wxyz[1] / n; val y = wxyz[2] / n; val z = wxyz[3] / n
            val r = floatArrayOf(
                1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
            // G F = [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]; times R^T: row i of the result is (G F)[i] . R^T.
            val gf = arrayOf(floatArrayOf(-1f, 0f, 0f), floatArrayOf(0f, 0f, 1f), floatArrayOf(0f, 1f, 0f))
            return FloatArray(9) { k -> val i = k / 3; val j = k % 3; (0 until 3).sumOf { m -> (gf[i][m] * r[3 * j + m]).toDouble() }.toFloat() }
        }

        /** The pose rotation in a sam3d-objects-run result.json ("pose": {..., "rotation": [w, x, y, z]}). */
        fun poseRotation(resultJson: String): FloatArray? {
            val pose = Regex("\"pose\"\\s*:\\s*\\{([^}]*)\\}").find(resultJson)?.groupValues?.get(1) ?: return null
            val nums = Regex("\"rotation\"\\s*:\\s*\\[([^\\]]*)\\]").find(pose)?.groupValues?.get(1) ?: return null
            return nums.split(',').mapNotNull { it.trim().toFloatOrNull() }.toFloatArray().takeIf { it.size == 4 }
        }

        private fun Float.toRad() = (this * PI / 180.0).toFloat()
        private fun wrap(d: Float): Float { var x = d % 360f; if (x > 180f) x -= 360f; if (x <= -180f) x += 360f; return x }
        private fun normalize(a: FloatArray): FloatArray { val l = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); return floatArrayOf(a[0] / l, a[1] / l, a[2] / l) }
        private fun cross(a: FloatArray, b: FloatArray) = floatArrayOf(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    }
}
