// The Android app. Build it with cluster/build_app.sh (on the Rutgers cluster) or, with the
// Android SDK installed, ./gradlew :app:assembleDebug after export/export_onnx.py has put the
// models in app/src/main/assets/models.
pluginManagement { repositories { google(); mavenCentral(); gradlePluginPortal() } }
dependencyResolutionManagement { repositories { google(); mavenCentral() } }
rootProject.name = "reading-aid"
include(":core", ":app")
