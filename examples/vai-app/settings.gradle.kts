// vAi demo app (Compose Multiplatform). :shared holds the UI, view-models and host-side
// post-processing for every target; :desktopApp is the macOS (JVM) entry point and
// :androidApp the Android one (arm64-v8a; tools/build_android.sh builds its native side).
pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "vai-app"
include(":shared", ":desktopApp", ":androidApp")
