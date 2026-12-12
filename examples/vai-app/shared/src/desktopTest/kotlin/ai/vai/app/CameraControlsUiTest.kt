/*=============================================================================
  Written by   (contributor)
  Test         The camera panel's controls on a phone-sized portrait window
               (the camera itself is Android only; a photo stands in for the
               preview / review): live -> shutter -> review -> keep, retake,
               exit, screenshotted in Korean.
=============================================================================*/

package ai.vai.app

import ai.vai.app.i18n.Lang
import ai.vai.app.i18n.LocalLang
import ai.vai.app.ui.CameraLiveBar
import ai.vai.app.ui.CameraReviewBar
import ai.vai.app.ui.CameraSession
import ai.vai.app.ui.CameraStage
import ai.vai.app.ui.toImageBitmap
import ai.vai.app.vision.DesktopVisionIo
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.runDesktopComposeUiTest
import androidx.compose.ui.unit.dp
import kotlin.test.Test
import kotlin.test.assertEquals

@OptIn(ExperimentalTestApi::class)
class CameraControlsUiTest {
    @Test
    fun liveReviewKeepRetakeExit() = runDesktopComposeUiTest(412, 860) {
        val deleted = mutableListOf<String>()
        val s = CameraSession(discard = { deleted += it })
        val photo = DesktopVisionIo().loadImage(TestEnv.dogJpg.path).toImageBitmap()
        var exited: List<String>? = null
        setContent {
            CompositionLocalProvider(LocalLang provides Lang.KO) {
                MaterialTheme {
                    Column(Modifier.fillMaxSize().background(Color.Black)) {
                        Box(Modifier.weight(1f).fillMaxWidth()) {
                            Image(photo, null, Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
                        }
                        if (s.stage is CameraStage.Review) {
                            Text("찍은 사진을 확인하세요. 모델에는 이 파일이 들어갑니다.", color = Color.White,
                                modifier = Modifier.padding(horizontal = 12.dp))
                            CameraReviewBar(s) { exited = s.exit() }
                        } else CameraLiveBar(s, canFlip = true, onShutter = { val id = s.shutter(); if (id > 0) s.captured("/c/shot-${s.kept.size + 1}.jpg", id) }, onFinish = {})
                    }
                }
            }
        }
        onNodeWithTag("camera_done").assertIsNotEnabled()
        onNodeWithTag("camera_flip").performClick()
        assertEquals(true, s.front)
        shot("40_camera_live")
        onNodeWithTag("camera_capture").performClick()
        waitForIdle()
        shot("41_camera_review")
        onNodeWithTag("camera_keep").performClick()
        waitForIdle()
        onNodeWithTag("camera_done").assertIsEnabled()
        shot("42_camera_live_kept")
        onNodeWithTag("camera_capture").performClick()
        onNodeWithTag("camera_retake").performClick()
        waitForIdle()
        assertEquals(listOf("/c/shot-2.jpg"), deleted)
        onNodeWithTag("camera_capture").performClick()
        onNodeWithTag("camera_exit").performClick()
        waitForIdle()
        assertEquals(listOf("/c/shot-1.jpg"), exited)
        assertEquals(listOf("/c/shot-2.jpg", "/c/shot-2.jpg"), deleted)
    }
}
