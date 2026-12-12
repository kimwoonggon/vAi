// :androidApp - the Android entry point (arm64-v8a, API 33+): an Activity around :shared's
// App(), the Photo Picker, CameraX and MediaStore. tools/build_android.sh builds the native
// side first (NDK) and stages it under build/vai/: jniLibs/ (libvai_app.so and the adb
// programs packed as lib*.so) and assets/ (the SPIR-V shaders, the sample photos). Gradle
// only packs them, so the APK never carries a library older than its sources (the script
// checks). Weights never go into the APK: the Models tab installs them on the device.
plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

val vaiStaged = layout.buildDirectory.dir("vai")

android {
    namespace = "ai.vai.app.android"
    compileSdk { version = release(37) { minorApiLevel = 2 } }   // androidx compose 1.13 needs 37.1+
    ndkVersion = "29.0.14206865"

    defaultConfig {
        applicationId = "ai.vai.app"
        minSdk = 33          // the first Android with a Vulkan 1.3 loader (EVA's minimum)
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
        ndk { abiFilters += "arm64-v8a" }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures { compose = true }

    sourceSets {
        getByName("main") {
            jniLibs.directories.add(vaiStaged.get().dir("jniLibs").asFile.path)
            assets.directories.add(vaiStaged.get().dir("assets").asFile.path)
        }
    }

    packaging {
        // The adb programs run as processes from nativeLibraryDir, so the libraries are
        // extracted on install instead of being mapped from the APK.
        jniLibs { useLegacyPackaging = true }
        // kotlinx-coroutines' debug-agent class table: not needed in the app (and a *.bin).
        resources { excludes += "DebugProbesKt.bin" }
    }
}

kotlin { jvmToolchain(17) }

tasks.named("preBuild") {
    doFirst {
        val lib = vaiStaged.get().file("jniLibs/arm64-v8a/libvai_app.so").asFile
        if (!lib.isFile) throw GradleException("native side not staged: run tools/build_android.sh")
    }
}

dependencies {
    implementation(project(":shared"))
    val compose = "1.13.0"   // Compose Multiplatform, as :shared
    implementation("org.jetbrains.compose.runtime:runtime:$compose")
    implementation("org.jetbrains.compose.foundation:foundation:$compose")
    implementation("org.jetbrains.compose.material3:material3:$compose")
    implementation("org.jetbrains.compose.ui:ui:$compose")
    implementation("androidx.activity:activity-compose:1.12.4")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.10.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.13.0")
    val camerax = "1.4.2"
    implementation("androidx.camera:camera-core:$camerax")
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.camera:camera-view:$camerax")
}
