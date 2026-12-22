// Plain Kotlin, no Android: the same reading code runs in the app and on a desktop
// (android/jvm, used to score it on the test photos).
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins { kotlin("jvm") }

java { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
kotlin { compilerOptions { jvmTarget.set(JvmTarget.JVM_17) } }

dependencies {
    // The app brings onnxruntime-android, the desktop build onnxruntime: same Java API.
    compileOnly("com.microsoft.onnxruntime:onnxruntime:1.20.0")
}
