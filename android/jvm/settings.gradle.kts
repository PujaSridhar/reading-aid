// Desktop build of the shared reading code and its test runner (no Android SDK needed):
//   gradle -p android/jvm :evalcli:installDist
pluginManagement { repositories { gradlePluginPortal(); mavenCentral() } }
dependencyResolutionManagement { repositories { mavenCentral() } }
rootProject.name = "reading-aid-jvm"
include(":core", ":evalcli", ":appcheck", ":robotest")
project(":core").projectDir = file("../core")
project(":evalcli").projectDir = file("../evalcli")
project(":appcheck").projectDir = file("../appcheck")
project(":robotest").projectDir = file("../robotest")
