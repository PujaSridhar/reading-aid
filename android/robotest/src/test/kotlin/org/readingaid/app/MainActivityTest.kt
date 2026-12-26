package org.readingaid.app

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Looper
import android.provider.MediaStore
import android.speech.tts.TextToSpeech
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.ScrollView
import android.widget.TextView
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import org.robolectric.shadows.ShadowTextToSpeech
import java.io.File
import java.io.FileInputStream
import java.util.Locale

/**
 * The app's one screen in a simulated Android 13 phone, with the real models and a real photo.
 * What it can't cover: a real camera app, a real voice, and real phone speed.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [33])
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class MainActivityTest {

    @Test
    fun opensWithLabelledButtons() {
        val a = Robolectric.buildActivity(TestActivity::class.java).setup().get()
        val b = buttons(a)
        assertEquals(listOf("Read a sign", "Language: Kannada", "Read a saved photo"), b.map { it.text.toString() })
        for (x in b) assertTrue("${x.text} has a spoken label", !x.contentDescription.isNullOrBlank())
        assertTrue("models loaded", b.all { it.isEnabled })
        println("SCREEN: ${b.map { it.text }} | ${statusText(a)}")
    }

    @Test
    fun readSignOpensCamera() {
        val a = Robolectric.buildActivity(TestActivity::class.java).setup().get()
        buttons(a).first { it.text == "Read a sign" }.performClick()
        val started = shadowOf(a).nextStartedActivityForResult
        assertNotNull("camera opened", started)
        assertEquals(MediaStore.ACTION_IMAGE_CAPTURE, started.intent.action)
        assertNotNull("photo place given to the camera", started.intent.getParcelableExtra<Uri>(MediaStore.EXTRA_OUTPUT))
        println("CAMERA: ${started.intent.action}")
    }

    @Test
    fun readsSavedPhotoAloud() {
        val path = System.getenv("SIGN_PHOTO") ?: ""
        assumeTrue("set SIGN_PHOTO to a sign photo", path.isNotEmpty() && File(path).exists())
        ShadowTextToSpeech.addLanguageAvailability(Locale("kn", "IN"))
        ShadowTextToSpeech.addLanguageAvailability(Locale("en", "IN"))
        val ctl = Robolectric.buildActivity(TestActivity::class.java).setup()
        val a = ctl.get()
        val tts = ShadowTextToSpeech.getLastTextToSpeechInstance()
        shadowOf(tts).onInitListener.onInit(TextToSpeech.SUCCESS)

        buttons(a).first { it.text == "Read a saved photo" }.performClick()
        val pick = shadowOf(a).nextStartedActivityForResult
        assertEquals(Intent.ACTION_GET_CONTENT, pick.intent.action)

        val uri = Uri.parse("content://media/external/images/media/4242")
        shadowOf(a.contentResolver).registerInputStreamSupplier(uri) { FileInputStream(path) }
        val t0 = System.currentTimeMillis()
        a.deliverResult(pick.requestCode, Activity.RESULT_OK, Intent().setData(uri))
        shadowOf(Looper.getMainLooper()).idle()
        println("WHILE_READING: ${statusText(a)} | buttons enabled: ${buttons(a).map { it.isEnabled }}")
        idleUntil(120_000) { buttons(a).first().isEnabled }
        val ms = System.currentTimeMillis() - t0

        val shown = statusText(a)
        val spoken = shadowOf(tts).spokenTextList
        println("SHOWN: ${shown.replace("\n", " | ")}")
        println("SPOKEN: $spoken")
        println("TIME_MS: $ms")
        assertFalse("no error", shown.startsWith("Sorry"))
        assertTrue("something spoken", spoken.any { it.isNotBlank() })
        assertFalse("no missing-voice message", shown.contains("voice isn't installed"))
        ctl.pause().stop().destroy()
    }
}
