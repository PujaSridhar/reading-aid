// Compile-only check of the app's Kotlin against the Android framework classes (Robolectric's
// android-all jar from Maven Central), so the app code can be checked without the Android SDK.
//   gradle -p android/jvm :appcheck:compileKotlin
plugins { kotlin("jvm") }

java { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
kotlin { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }
sourceSets { main { kotlin.srcDir("../app/src/main/kotlin") } }

dependencies {
    compileOnly("org.robolectric:android-all:15-robolectric-14663667")
    implementation(project(":core"))
    implementation("com.microsoft.onnxruntime:onnxruntime:1.20.0")
}
