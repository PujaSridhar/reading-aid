plugins {
    id("com.android.application")
    kotlin("android")
}

android {
    namespace = "org.readingaid.app"
    compileSdk = 35
    defaultConfig {
        applicationId = "org.readingaid.app"
        minSdk = 29  // Android 10 and later: photos are saved without asking for storage permission
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"
        // most phones from the last ten years; leaving out the rest keeps the app smaller
        ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a") }
    }
    buildTypes { release { isMinifyEnabled = false } }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    androidResources { noCompress += "onnx" }
}

dependencies {
    implementation(project(":core"))
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
}
