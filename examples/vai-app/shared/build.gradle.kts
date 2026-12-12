// :shared - everything the targets share: Compose UI (Material 3), view-models, the model
// catalog, host-side post-processing (masks, RLE, boxes) and strings (Korean first).
//   commonMain    pure Kotlin + Compose, no JVM- or Android-only API
//   jvmSharedMain the JVM pieces both targets share: JNI (libvai_app), the model store
//                 (downloads, SAM 3.1's prepare / import), the native engines
//   desktopMain   the JVM desktop's pieces: dialogs, ImageIO, the desktop environment
//   androidMain   Android's: Bitmap decode / PNG export, the image bitmaps
//   commonTest    unit tests (view-models, post-processing, catalog, strings)
//   desktopTest   Compose UI tests with screenshots, downloader tests on a local
//                 HTTP server, JNI smoke tests on the real models (-Pvai.smoke=true)
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import java.time.Duration

plugins {
    kotlin("multiplatform")
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.compose")
    id("com.android.kotlin.multiplatform.library")
}

val composeVersion = "1.13.0"

kotlin {
    jvmToolchain(17)
    jvm("desktop") {
        compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }
    }
    android {
        namespace = "ai.vai.app.shared"
        compileSdk { version = release(37) { minorApiLevel = 2 } }   // androidx compose 1.13 needs 37.1+
        minSdk = 33
        compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }
    }

    sourceSets {
        commonMain.dependencies {
            implementation("org.jetbrains.compose.runtime:runtime:$composeVersion")
            implementation("org.jetbrains.compose.foundation:foundation:$composeVersion")
            implementation("org.jetbrains.compose.material3:material3:$composeVersion")
            implementation("org.jetbrains.compose.ui:ui:$composeVersion")
            // BackHandler (system Back: sheets, selections, the previous tab).
            implementation("org.jetbrains.compose.ui:ui-backhandler:$composeVersion")
            implementation("org.jetbrains.compose.material:material-icons-extended:1.7.3")
            implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.11.0")
            implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.13.0")
        }
        commonTest.dependencies {
            implementation(kotlin("test"))
            implementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.11.0")
        }
        val jvmSharedMain by creating { dependsOn(commonMain.get()) }
        androidMain.get().dependsOn(jvmSharedMain)
        androidMain.dependencies {
            implementation("androidx.exifinterface:exifinterface:1.4.1")
        }
        val desktopMain by getting {
            dependsOn(jvmSharedMain)
            dependencies {
                implementation(compose.desktop.currentOs)
                implementation("org.jetbrains.kotlinx:kotlinx-coroutines-swing:1.11.0")
            }
        }
        val desktopTest by getting {
            dependencies {
                implementation(compose.desktop.currentOs)
                implementation("org.jetbrains.compose.ui:ui-test-junit4:$composeVersion")
                implementation("junit:junit:4.13.2")
            }
        }
    }
}

val nativeDir = rootProject.layout.projectDirectory.dir("build/native").asFile
val resultDir = providers.gradleProperty("vai.resultDir").orElse(
    rootProject.layout.buildDirectory.dir("test-results-vai").map { it.asFile.path })

tasks.named<Test>("desktopTest") {
    // The JNI library from tools/build_native.sh; KosmicKrisp is the Mac's Vulkan driver.
    systemProperty("java.library.path", nativeDir.path)
    environment("VK_ICD_FILENAMES", "/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json")
    systemProperty("vai.smoke", providers.gradleProperty("vai.smoke").orElse("false").get())
    systemProperty("vai.download", providers.gradleProperty("vai.download").orElse("false").get())
    systemProperty("vai.resultDir", resultDir.get())
    providers.gradleProperty("vai.modelsDir").orNull?.let { systemProperty("vai.modelsDir", it) }
    providers.gradleProperty("vai.smokeModels").orNull?.let { systemProperty("vai.smokeModels", it) }
    providers.gradleProperty("vai.sam3.import").orNull?.let { systemProperty("vai.sam3.import", it) }
    // FaceSwapNativeTest: convert-checkpoint.py's folder (and its samples and the e2e golden next to it).
    providers.gradleProperty("vai.faceswapDir").orNull?.let { systemProperty("vai.faceswapDir", it) }
    for (k in listOf("vai.sileroOnnx", "vai.sileroDir", "vai.vadWavs", "vai.qwenFiles", "vai.qwenTokenizerRef", "vai.qwenDir", "vai.asrWavs"))
        providers.gradleProperty(k).orNull?.let { systemProperty(k, it) }
    // tools/qa_sam3.py: the SAM 3.1 prompt x photo QA plan (Sam3QaTest).
    providers.gradleProperty("vai.qa").orNull?.let { systemProperty("vai.qa", it) }
    providers.gradleProperty("vai.click").orNull?.let { systemProperty("vai.click", it) }
    providers.gradleProperty("vai.splatPly").orNull?.let { systemProperty("vai.splatPly", it) }
    // Sam3dEndToEndTest and the interim SAM 3D backend's settings (ReferenceHarnessBackend.kt).
    for (k in listOf("vai.sam3dE2e", "vai.sam3dPrompt", "vai.sam3d.python", "vai.sam3d.reference", "vai.sam3d.ckpt",
            "vai.sam3d.dinov2", "vai.sam3d.official", "vai.sam3d.steps", "vai.sam3d.quality", "vai.sam3d.threads",
            "vai.sam3dBackend", "vai.sam3d.run", "vai.sam3d.vaiCkpt", "vai.sam3d.preprocess",
            "vai.sam3d.prerun", "vai.sam3d.mogeCkpt"))
        providers.gradleProperty(k).orNull?.let { systemProperty(k, it) }
    maxHeapSize = "4g"
    testLogging { events("passed", "failed", "skipped"); showStandardStreams = false }
    // Native smoke tests keep one GPU context; never run classes in parallel.
    maxParallelForks = 1
    outputs.upToDateWhen { false }
    // A hung UI or GPU test must not hang the runner. The SAM 3D end-to-end run (the interim
    // CPU backend) takes longer than everything else together: more time when it is asked for.
    timeout.set(Duration.ofMinutes(if (providers.gradleProperty("vai.sam3dE2e").isPresent) 180L else 40L))
    // runDesktopComposeUiTest's outer runTest takes kotlinx-coroutines-test's default (60 s,
    // checked when the body returns): the end-to-end body runs for most of an hour.
    if (providers.gradleProperty("vai.sam3dE2e").isPresent) systemProperty("kotlinx.coroutines.test.default_timeout", "180m")
}
