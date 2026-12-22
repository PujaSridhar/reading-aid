// Desktop runner for the reading code: reads photos given as raw RGB files and prints
// what it read, one JSON line per photo (bench/eval_kotlin.py drives it and scores it).
plugins { kotlin("jvm"); application }

java { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
kotlin { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }

dependencies {
    implementation(project(":core"))
    implementation("com.microsoft.onnxruntime:onnxruntime:1.20.0")
}
application { mainClass.set("org.readingaid.evalcli.MainKt") }
