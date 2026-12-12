// :desktopApp - the macOS (JVM) entry point: a window around :shared's App().
//   ./gradlew :desktopApp:run       (after tools/build_native.sh)
import org.jetbrains.compose.desktop.application.dsl.TargetFormat

plugins {
    kotlin("jvm")
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.compose")
}

kotlin { jvmToolchain(17) }

dependencies {
    implementation(project(":shared"))
    implementation(compose.desktop.currentOs)
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-swing:1.11.0")
}

val nativeDir = rootProject.layout.projectDirectory.dir("build/native").asFile

compose.desktop {
    application {
        mainClass = "ai.vai.app.desktop.MainKt"
        jvmArgs += listOf("-Djava.library.path=${nativeDir.path}", "-Xmx4g")
        nativeDistributions {
            targetFormats(TargetFormat.Dmg)
            packageName = "vAi"
            packageVersion = "1.0.0"
            macOS {
                // The voice tab's microphone (macOS asks once; audio is never stored).
                infoPlist {
                    extraKeysRawXml = """
                        <key>NSMicrophoneUsageDescription</key>
                        <string>vAi turns your speech into text on this Mac. Nothing is recorded to disk.</string>
                    """.trimIndent()
                }
            }
        }
    }
}

tasks.withType<JavaExec>().configureEach {
    environment("VK_ICD_FILENAMES", "/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json")
    providers.gradleProperty("vai.args").orNull?.let { args(it.split(" ")) }
}
