/*=============================================================================
  Written by   (contributor)
  Test         The camera panel's state machine: live -> capturing -> review,
               then retake (shot deleted), keep (counted, back to live) or
               exit (an unkept shot deleted, kept ones handed over); the lens
               flips only while live.
=============================================================================*/

package ai.vai.app

import ai.vai.app.ui.CameraSession
import ai.vai.app.ui.CameraStage
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class CameraSessionTest {
    private val deleted = mutableListOf<String>()
    private val s = CameraSession(discard = { deleted += it })

    private fun shoot(path: String) {
        val id = s.shutter()
        assertTrue(id > 0)
        assertEquals(CameraStage.Capturing, s.stage)
        s.captured(path, id)
        assertEquals(CameraStage.Review(path), s.stage)
    }

    @Test
    fun retakeDeletesTheShotAndGoesBackToLive() {
        shoot("/c/1.jpg")
        s.retake()
        assertEquals(CameraStage.Live, s.stage)
        assertEquals(listOf("/c/1.jpg"), deleted)
        assertTrue(s.kept.isEmpty())
        assertFalse(s.canFinish)
    }

    @Test
    fun keepCountsUpAndReturnsToLiveForMore() {
        shoot("/c/1.jpg"); s.keep()
        assertEquals(CameraStage.Live, s.stage)
        assertTrue(s.canFinish)
        shoot("/c/2.jpg"); s.retake()
        shoot("/c/3.jpg"); s.keep()
        assertEquals(listOf("/c/1.jpg", "/c/3.jpg"), s.kept.toList())
        assertEquals(listOf("/c/2.jpg"), deleted)
    }

    @Test
    fun exitDeletesTheUnkeptShotAndHandsOverTheKeptOnes() {
        shoot("/c/1.jpg"); s.keep()
        shoot("/c/2.jpg")
        assertFalse(s.canFinish, "no 'Use n photos' while a shot is under review")
        assertEquals(listOf("/c/1.jpg"), s.exit())
        assertEquals(listOf("/c/2.jpg"), deleted)
        assertEquals(CameraStage.Live, s.stage)
    }

    @Test
    fun exitWithNothingKeptHandsOverNothing() {
        shoot("/c/1.jpg")
        assertTrue(s.exit().isEmpty())
        assertEquals(listOf("/c/1.jpg"), deleted)
    }

    @Test
    fun flipOnlyWhileLiveAndRemembered() {
        assertFalse(s.front)
        assertTrue(s.flip()); assertTrue(s.front)
        shoot("/c/1.jpg")
        assertFalse(s.flip(), "no flip under review")
        s.keep()
        assertTrue(s.front, "the lens stays while the panel is open")
        assertTrue(s.shutter() > 0)
        assertFalse(s.flip(), "no flip mid-capture")
        assertEquals(-1, s.shutter(), "one capture at a time")
    }

    @Test
    fun aFailedCaptureReturnsToLiveWithTheError() {
        val g = s.bindGeneration
        assertTrue(s.shutter() > 0)
        s.captureFailed("camera busy")
        assertEquals(CameraStage.Live, s.stage)
        assertEquals("camera busy", s.error)
        assertEquals(g + 1, s.bindGeneration, "an error rebinds the camera")
        assertTrue(s.shutter() > 0)
        assertEquals(null, s.error)
    }

    @Test
    fun aShotArrivingAfterExitIsDeleted() {
        val id = s.shutter()
        s.exit()
        s.captured("/c/late.jpg", id)
        assertEquals(listOf("/c/late.jpg"), deleted)
        assertEquals(CameraStage.Live, s.stage)
    }

    @OptIn(ExperimentalCoroutinesApi::class)
    @Test
    fun aCaptureThatNeverAnswersTimesOutBackToLive() = runTest {
        // The phone case: a retake, then the next capture's callback never comes.
        shoot("/c/1.jpg"); s.retake()
        val g = s.bindGeneration
        val id = s.shutter()
        launch { s.watchdog(id) }
        advanceTimeBy(CameraSession.CAPTURE_TIMEOUT_MS - 1); runCurrent()
        assertEquals(CameraStage.Capturing, s.stage, "still waiting just before the timeout")
        advanceTimeBy(2); runCurrent()
        assertEquals(CameraStage.Live, s.stage)
        assertTrue(s.timedOut)
        assertEquals(g + 1, s.bindGeneration, "a timeout rebinds the camera")
        // The shutter works again, and the stuck capture's late answer is deleted, not shown.
        val next = s.shutter()
        assertTrue(next > 0)
        assertFalse(s.timedOut)
        s.captured("/c/stale.jpg", id)
        assertEquals(CameraStage.Capturing, s.stage)
        assertTrue("/c/stale.jpg" in deleted)
        s.captured("/c/2.jpg", next)
        assertEquals(CameraStage.Review("/c/2.jpg"), s.stage)
    }

    @OptIn(ExperimentalCoroutinesApi::class)
    @Test
    fun anAnsweredCaptureIsNotTimedOut() = runTest {
        val id = s.shutter()
        launch { s.watchdog(id) }
        s.captured("/c/1.jpg", id)
        advanceTimeBy(CameraSession.CAPTURE_TIMEOUT_MS + 1); runCurrent()
        assertEquals(CameraStage.Review("/c/1.jpg"), s.stage)
        assertFalse(s.timedOut)
    }
}
