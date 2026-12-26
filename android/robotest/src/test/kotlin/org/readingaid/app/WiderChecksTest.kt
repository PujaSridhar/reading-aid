package org.readingaid.app

import android.app.Activity
import android.content.ActivityNotFoundException
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import android.os.Looper
import android.provider.MediaStore
import android.speech.tts.TextToSpeech
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.android.controller.ActivityController
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import org.robolectric.shadows.ShadowTextToSpeech
import java.io.File
import java.util.Locale
import kotlin.random.Random

/**
 * The cases that could go wrong in someone's hands, in the simulated Android 13 phone:
 * every held-out sign in one sitting, photos with no text, huge, tiny, sideways or broken
 * photos, a missing voice, a cancelled or missing camera, switching languages, and leaving
 * the app mid-reading. Needs MODELS_DIR, plus HELDOUT_TSV and HELDOUT_IMAGES for the sign photos.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [33])
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class WiderChecksTest {
    private lateinit var ctl: ActivityController<TestActivity>
    private lateinit var a: TestActivity
    private lateinit var tts: TextToSpeech
    private val tmp = File(System.getProperty("java.io.tmpdir"), "robotest-${System.nanoTime()}").apply { mkdirs() }

    private val heldout: List<Pair<String, List<String>>> by lazy {
        val tsv = System.getenv("HELDOUT_TSV") ?: ""
        if (tsv.isEmpty() || !File(tsv).exists()) emptyList()
        else File(tsv).readLines().filter { it.isNotBlank() && !it.startsWith("#") }.map {
            val (f, t) = it.split("\t", limit = 2); f to t.split("|").map { x -> x.trim() }
        }
    }
    private fun photo(name: String) = File(System.getenv("HELDOUT_IMAGES") ?: "", name)
    private fun aSign(): File { assumeTrue("set HELDOUT_TSV and HELDOUT_IMAGES", heldout.isNotEmpty()); return photo("8.JPG") }
    private fun bigSign(): File { assumeTrue("set HELDOUT_TSV and HELDOUT_IMAGES", heldout.isNotEmpty()); return photo("758.jpg") }

    private fun open(voices: List<String> = listOf("kn", "en"), ttsOk: Boolean? = true) {
        ShadowTextToSpeech.reset()
        for (v in voices) ShadowTextToSpeech.addLanguageAvailability(Locale(v, "IN"))
        ctl = Robolectric.buildActivity(TestActivity::class.java).setup()
        a = ctl.get()
        tts = ShadowTextToSpeech.getLastTextToSpeechInstance()
        if (ttsOk != null) initVoice(ttsOk)
    }
    private fun initVoice(ok: Boolean) {
        shadowOf(tts).onInitListener.onInit(if (ok) TextToSpeech.SUCCESS else TextToSpeech.ERROR)
        shadowOf(Looper.getMainLooper()).idle()
    }
    private fun spoken(): List<String> = shadowOf(tts).spokenTextList.toList()

    @Before fun setUp() { TestActivity.modelsDir = null }
    @After fun tearDown() { if (::ctl.isInitialized) runCatching { ctl.pause().stop().destroy() }; tmp.deleteRecursively() }

    private fun save(b: Bitmap, name: String, quality: Int = 92): File =
        File(tmp, name).also { f -> f.outputStream().use { b.compress(Bitmap.CompressFormat.JPEG, quality, it) } }

    // ---- every held-out sign, one after another in one sitting ----

    @Test
    fun allHeldoutSigns() {
        assumeTrue("set HELDOUT_TSV and HELDOUT_IMAGES", heldout.isNotEmpty())
        open()
        val kn = Regex("[\u0c80-\u0cff]")
        val punct = Regex("[\\p{P}\\p{S}&&[^\u0c80-\u0cff]]")
        var gt = 0; var hit = 0; var pred = 0; var allRight = 0; val times = ArrayList<Long>()
        val errors = ArrayList<String>()
        for ((f, lines) in heldout) {
            val before = spoken().size
            val t0 = System.currentTimeMillis()
            val shown = readSavedPhoto(a, photo(f))
            times.add(System.currentTimeMillis() - t0)
            if (shown.startsWith("Sorry")) errors.add("$f: $shown")
            val g = lines.flatMap { it.split(" ") }.filter { kn.containsMatchIn(it) }.groupingBy { it }.eachCount()
            val p = shown.split("\n").flatMap { punct.replace(it, "").split(" ") }.filter { kn.containsMatchIn(it) }.groupingBy { it }.eachCount()
            val h = g.entries.sumOf { (w, c) -> minOf(c, p[w] ?: 0) }
            gt += g.values.sum(); pred += p.values.sum(); hit += h
            if (h == g.values.sum()) allRight++
            val said = spoken().drop(before).filter { it.isNotBlank() && it != "Reading." }.joinToString(" / ")
            println("SIGN $f found $h/${g.values.sum()} | truth: ${lines.joinToString(" / ")} | said: $said")
        }
        times.sort()
        println("ALL_SIGNS: photos=${heldout.size} words=$gt recall=${"%.3f".format(hit.toDouble() / gt)} " +
            "precision=${"%.3f".format(hit.toDouble() / maxOf(pred, 1))} all_right=$allRight " +
            "median_ms=${times[times.size / 2]} max_ms=${times.last()} errors=${errors.size}")
        assertTrue("no photo failed: $errors", errors.isEmpty())
        assertTrue("reads at least 55% of words", hit.toDouble() / gt >= 0.55)
    }

    // ---- photos that aren't a clean sign ----

    @Test
    fun photoWithNoText() {
        open()
        val rnd = Random(1)
        val b = Bitmap.createBitmap(1200, 900, Bitmap.Config.ARGB_8888)
        for (y in 0 until 900) for (x in 0 until 1200) {
            val v = 90 + y / 8 + rnd.nextInt(12)
            b.setPixel(x, y, Color.rgb(v, v + 10, v + 25))
        }
        val shown = readSavedPhoto(a, save(b, "wall.jpg"))
        println("NO_TEXT: $shown | said: ${spoken()}")
        assertTrue(shown.startsWith("I couldn't find any text"))
        assertTrue(spoken().any { it.startsWith("I couldn't find any text") })
    }

    @Test
    fun tinyPhoto() {
        open()
        val b = Bitmap.createBitmap(16, 12, Bitmap.Config.ARGB_8888).apply { eraseColor(Color.WHITE) }
        val shown = readSavedPhoto(a, save(b, "tiny.jpg"))
        println("TINY: $shown")
        assertFalse(shown.startsWith("Sorry"))
    }

    @Test
    fun brokenFile() {
        open()
        val f = File(tmp, "broken.jpg").apply { writeText("this is not a photo") }
        val shown = readSavedPhoto(a, f)
        println("BROKEN: $shown | said: ${spoken()}")
        assertTrue(shown.startsWith("Sorry, something went wrong"))
        assertTrue(spoken().any { it.startsWith("Sorry") })
        assertTrue("buttons work again", buttons(a).all { it.isEnabled })
    }

    @Test
    fun hugePhotoReadsLikeTheOriginal() {
        val sign = bigSign()   // a 4096-pixel phone photo, made twice as big
        open()
        val normal = readSavedPhoto(a, sign)
        val src = BitmapFactory.decodeFile(sign.path)
        val w = 8192; val h = src.height * w / src.width
        val big = Bitmap.createScaledBitmap(src, w, h, true)
        val f = save(big, "huge.jpg"); big.recycle()
        val rt = Runtime.getRuntime(); System.gc()
        val before = rt.totalMemory() - rt.freeMemory()
        val t0 = System.currentTimeMillis()
        val shown = readSavedPhoto(a, f)
        val ms = System.currentTimeMillis() - t0
        val used = (rt.totalMemory() - rt.freeMemory() - before) / 1_000_000
        println("HUGE: ${w}x$h (${f.length() / 1_000_000} MB file) read in $ms ms | normal: ${normal.replace("\n", " / ")} | huge: ${shown.replace("\n", " / ")} | extra heap ~${used} MB")
        assertFalse(shown.startsWith("Sorry"))
        assertEquals(normal, shown)
    }

    @Test
    fun sidewaysPhotoWithCameraTag() {
        val sign = aSign()
        open()
        val normal = readSavedPhoto(a, sign)
        val src = BitmapFactory.decodeFile(sign.path)
        // The camera stores the picture turned and a tag saying how to turn it upright.
        val turned = Bitmap.createBitmap(src, 0, 0, src.width, src.height, Matrix().apply { postRotate(-90f) }, true)
        val f = save(turned, "sideways.jpg")
        ExifInterface(f.path).apply { setAttribute(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_ROTATE_90.toString()); saveAttributes() }
        val shown = readSavedPhoto(a, f)
        println("SIDEWAYS_TAGGED: normal: ${normal.replace("\n", " / ")} | tagged: ${shown.replace("\n", " / ")}")
        assertEquals(normal, shown)
    }

    @Test
    fun sidewaysPhotoWithoutTag() {
        val sign = aSign()
        open()
        val src = BitmapFactory.decodeFile(sign.path)
        val turned = Bitmap.createBitmap(src, 0, 0, src.width, src.height, Matrix().apply { postRotate(90f) }, true)
        val shown = readSavedPhoto(a, save(turned, "sideways-untagged.jpg"))
        println("SIDEWAYS_UNTAGGED: ${shown.replace("\n", " / ")} | said: ${spoken()}")
        assertFalse(shown.startsWith("Sorry"))
    }

    // ---- voices ----

    @Test
    fun missingKannadaVoiceIsExplained() {
        val sign = aSign()
        open(voices = listOf("en"))
        val shown = readSavedPhoto(a, sign)
        println("NO_KN_VOICE: ${shown.replace("\n", " / ")} | said: ${spoken()}")
        assertTrue(shown.contains("The Kannada voice isn't installed on this phone"))
        assertTrue(spoken().any { it.contains("Kannada voice isn't installed") })
    }

    @Test
    fun speechEngineFailsToStart() {
        val sign = aSign()
        open(ttsOk = false)
        val shown = readSavedPhoto(a, sign)
        println("TTS_FAILED: ${shown.replace("\n", " / ")} | said: ${spoken()}")
        assertFalse(shown.startsWith("Sorry"))
        assertTrue("text still shown", shown.startsWith("ಬು"))
        assertTrue("says why it is silent", shown.contains("Speech isn't working on this phone"))
    }

    @Test
    fun slowVoiceStartStillSpeaks() {
        val sign = aSign()
        open(ttsOk = null)                      // the voice is still starting when the photo is read
        val shown = readSavedPhoto(a, sign)
        val early = spoken()
        initVoice(true)
        println("SLOW_VOICE: before ready: $early | after: ${spoken()}")
        assertTrue(early.isEmpty())
        assertTrue("reading spoken once ready", spoken().any { shown.startsWith(it) })
    }

    @Test
    fun messagesAreSpokenNotLeftToTalkBack() {
        open()
        assertEquals("status is not a live region (TalkBack would talk over the app's voice)",
            android.view.View.ACCESSIBILITY_LIVE_REGION_NONE, statusView(a).accessibilityLiveRegion)
        button(a, "Read a sign").performClick()
        val cam = shadowOf(a).nextStartedActivityForResult
        a.deliverResult(cam.requestCode, Activity.RESULT_CANCELED, null)
        shadowOf(Looper.getMainLooper()).idle()
        println("SPOKEN_MESSAGES: ${spoken()}")
        assertTrue(spoken().contains("No photo was taken."))
    }

    // ---- camera ----

    @Test
    fun cameraPhotoIsReadThenDeleted() {
        val sign = aSign()
        open()
        button(a, "Read a sign").performClick()
        val cam = shadowOf(a).nextStartedActivityForResult
        @Suppress("DEPRECATION") val uri = cam.intent.getParcelableExtra<Uri>(MediaStore.EXTRA_OUTPUT)!!
        shadowOf(a.contentResolver).registerInputStreamSupplier(uri) { sign.inputStream() }
        a.deliverResult(cam.requestCode, Activity.RESULT_OK, null)
        shadowOf(Looper.getMainLooper()).idle()
        idleUntil(180_000) { buttons(a).all { it.isEnabled } }
        val shown = statusText(a)
        println("CAMERA_PHOTO: ${shown.replace("\n", " / ")} | deleted: ${shadowOf(a.contentResolver).deletedUris}")
        assertFalse(shown.startsWith("Sorry"))
        assertTrue("photo removed from the gallery", uri in shadowOf(a.contentResolver).deletedUris)
    }

    @Test
    fun cameraCancelled() {
        open()
        button(a, "Read a sign").performClick()
        val cam = shadowOf(a).nextStartedActivityForResult
        @Suppress("DEPRECATION") val uri = cam.intent.getParcelableExtra<Uri>(MediaStore.EXTRA_OUTPUT)!!
        a.deliverResult(cam.requestCode, Activity.RESULT_CANCELED, null)
        shadowOf(Looper.getMainLooper()).idle()
        println("CAMERA_CANCELLED: ${statusText(a)} | said: ${spoken()}")
        assertEquals("No photo was taken.", statusText(a))
        assertTrue(spoken().contains("No photo was taken."))
        assertTrue("empty photo removed", uri in shadowOf(a.contentResolver).deletedUris)
        assertTrue(buttons(a).all { it.isEnabled })
    }

    @Test
    fun noCameraApp() {
        open()
        shadowOf(RuntimeEnvironment.getApplication()).checkActivities(true)
        var thrown: Throwable? = null
        try { button(a, "Read a sign").performClick() } catch (e: ActivityNotFoundException) { thrown = e }
        println("NO_CAMERA: ${statusText(a)} | crashed: ${thrown != null}")
        assertTrue("no crash", thrown == null)
        assertEquals("No camera app was found on this phone.", statusText(a))
        assertTrue(spoken().contains("No camera app was found on this phone."))
    }

    // ---- languages ----

    @Test
    fun languageButtonCyclesAndIsRemembered() {
        // Seven languages as the app ships them (all pointed at the one reader here: this checks the button, not reading).
        val src = File(System.getenv("MODELS_DIR"))
        val dir = File(tmp, "models7").apply { mkdirs() }
        src.listFiles()!!.filter { it.name != "models.json" }.forEach { java.nio.file.Files.createSymbolicLink(File(dir, it.name).toPath(), it.toPath()) }
        val names = linkedMapOf("kn" to "Kannada", "hi" to "Hindi", "mr" to "Marathi", "ta" to "Tamil", "te" to "Telugu", "ml" to "Malayalam", "bn" to "Bengali")
        val json = File(src, "models.json").readText()
        val reader = Regex("\"kn\":\\s*\\{\"reader\":\\s*\"(\\w+)\"").find(json)!!.groupValues[1]
        val langs = names.entries.joinToString(", ") { (c, n) -> "\"$c\": {\"reader\": \"$reader\", \"name\": \"$n\", \"block\": 3200, \"tts\": \"$c\"}" }
        File(dir, "models.json").writeText(json.replace(Regex("\"languages\":\\s*\\{[^}]*\\}\\s*\\}"), "\"languages\": {$langs}"))
        TestActivity.modelsDir = dir
        open()
        val seen = ArrayList<String>()
        repeat(8) { seen.add(button(a, "Language").text.toString()); button(a, "Language").performClick() }
        println("LANGUAGES: $seen")
        assertEquals(names.values.map { "Language: $it" } + "Language: Kannada", seen)
        // eight taps went once round and on to Hindi; closing and opening the app keeps it
        ctl.pause().stop().destroy()
        open()
        println("REMEMBERED: ${button(a, "Language").text}")
        assertEquals("Language: Hindi", button(a, "Language").text.toString())
        assertTrue(button(a, "Language").contentDescription.contains("Tap to change"))
    }

    // ---- leaving the app while it reads ----

    @Test
    fun leavingWhileReading() {
        val sign = aSign()
        open()
        button(a, "Read a saved photo").performClick()
        val pick = shadowOf(a).nextStartedActivityForResult
        val uri = Uri.parse("content://media/external/images/media/9999")
        shadowOf(a.contentResolver).registerInputStreamSupplier(uri) { sign.inputStream() }
        a.deliverResult(pick.requestCode, Activity.RESULT_OK, android.content.Intent().setData(uri))
        ctl.pause().stop().destroy()
        val end = System.currentTimeMillis() + 15_000
        while (System.currentTimeMillis() < end) { Thread.sleep(50); shadowOf(Looper.getMainLooper()).idle() }
        println("LEFT_MID_READING: no crash")
    }
}
