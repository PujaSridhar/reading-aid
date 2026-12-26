// Runs the app's screen in a simulated Android 13 phone (Robolectric) on a desktop computer, with
// the real models: opens the app, checks the buttons and their spoken labels, checks that Read a
// sign opens the camera, reads a saved sign photo and checks what is sent to the speech engine.
// No Android SDK, phone or emulator needed.
//   MODELS_DIR=<folder with models.json> SIGN_PHOTO=<a sign photo> gradle -p android/jvm :robotest:test
// MODELS_DIR defaults to the app's assets (filled by cluster/build_app.sh).
plugins { kotlin("jvm") }

java { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
kotlin { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }
sourceSets { main { kotlin.srcDir("../app/src/main/kotlin") } }

dependencies {
    compileOnly("org.robolectric:android-all:15-robolectric-14663667")
    implementation(project(":core"))
    implementation("com.microsoft.onnxruntime:onnxruntime:1.20.0")
    testImplementation("org.robolectric:android-all:15-robolectric-14663667")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.14.1") {
        // androidx.test lives only on Google's Maven; the few classes Robolectric touches are
        // stubbed in src/test/java/androidx (enough for a plain Activity test).
        exclude(group = "androidx.test"); exclude(group = "androidx.test.espresso")
    }
}

// Robolectric reads the app's manifest from the file the Android build would write.
val genDir = layout.buildDirectory.dir("robo")
val roboConfig by tasks.registering {
    inputs.file("../app/src/main/AndroidManifest.xml")
    outputs.dir(genDir)
    doLast {
        val out = genDir.get().asFile
        val manifest = file("../app/src/main/AndroidManifest.xml").readText()
            .replace("<manifest ", "<manifest package=\"org.readingaid.app\" ")
            .replace("android:name=\".MainActivity\"", "android:name=\"org.readingaid.app.MainActivity\"")
        File(out, "AndroidManifest.xml").writeText(manifest)
        val props = File(out, "res/com/android/tools"); props.mkdirs()
        File(props, "test_config.properties").writeText(
            "android_merged_manifest=${File(out, "AndroidManifest.xml").absolutePath}\n" +
            "android_custom_package=org.readingaid.app\n")
    }
}
sourceSets { test { resources.srcDir(genDir.map { it.dir("res") }) } }
tasks.named("processTestResources") { dependsOn(roboConfig) }
tasks.test {
    dependsOn(roboConfig)
    environment("MODELS_DIR", System.getenv("MODELS_DIR") ?: file("../app/src/main/assets/models").absolutePath)
    environment("SIGN_PHOTO", System.getenv("SIGN_PHOTO") ?: "")
    environment("HELDOUT_TSV", System.getenv("HELDOUT_TSV") ?: file("../../data/real_kn/heldout.tsv").absolutePath)
    environment("HELDOUT_IMAGES", System.getenv("HELDOUT_IMAGES") ?: file("../../data/real_kn/src/Kannada Text Scene Images").absolutePath)
    maxHeapSize = "4g"   // the huge-photo check makes an 8000-pixel-wide photo
    // Only the simulated Android 13 image is needed (the test runs on it).
    systemProperty("robolectric.enabledSdks", "33")
    // Robolectric downloads its simulated Android at the first run; ROBOLECTRIC_REPO points it at a mirror.
    System.getenv("ROBOLECTRIC_REPO")?.let { systemProperty("robolectric.dependency.repo.url", it) }
    testLogging { showStandardStreams = true; events("passed", "failed"); exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL }
}
