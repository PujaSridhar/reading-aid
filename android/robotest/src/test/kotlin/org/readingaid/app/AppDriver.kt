package org.readingaid.app

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Looper
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.ScrollView
import android.widget.TextView
import org.junit.Assert.assertTrue
import org.robolectric.Shadows.shadowOf
import java.io.File

/** The app's screen, with the model files read from MODELS_DIR instead of from inside an APK. */
class TestActivity : MainActivity() {
    companion object { var modelsDir: File? = null }
    override fun modelBytes(name: String): ByteArray = File(modelsDir ?: File(System.getenv("MODELS_DIR")), name).readBytes()
    /** Hands the app the photo the gallery would return, through its own result handler. */
    @Suppress("DEPRECATION")
    fun deliverResult(requestCode: Int, resultCode: Int, data: Intent?) = onActivityResult(requestCode, resultCode, data)
}

fun buttons(a: Activity): List<Button> {
    val out = ArrayList<Button>()
    fun walk(v: View) {
        if (v is Button) out.add(v)
        if (v is ViewGroup) for (i in 0 until v.childCount) walk(v.getChildAt(i))
    }
    walk(a.window.decorView)
    return out
}

fun button(a: Activity, prefix: String) = buttons(a).first { it.text.startsWith(prefix) }

/** The result text: the one TextView inside the screen's ScrollView. */
fun statusView(a: Activity): TextView {
    var t: TextView? = null
    fun walk(v: View) {
        if (v is ScrollView) { t = v.getChildAt(0) as TextView; return }
        if (v is ViewGroup) for (i in 0 until v.childCount) walk(v.getChildAt(i))
    }
    walk(a.window.decorView)
    return t!!
}

fun statusText(a: Activity) = statusView(a).text.toString()

fun idleUntil(timeoutMs: Long, done: () -> Boolean) {
    val end = System.currentTimeMillis() + timeoutMs
    while (!done()) {
        assertTrue("timed out", System.currentTimeMillis() < end)
        Thread.sleep(20)
        shadowOf(Looper.getMainLooper()).idle()
    }
}

private var nextId = 5000

/** Picks a photo file through the app's Read a saved photo button and waits for the reading to finish. */
fun readSavedPhoto(a: TestActivity, file: File): String {
    button(a, "Read a saved photo").performClick()
    val pick = shadowOf(a).nextStartedActivityForResult
    val uri = Uri.parse("content://media/external/images/media/${nextId++}")
    shadowOf(a.contentResolver).registerInputStreamSupplier(uri) { file.inputStream() }
    a.deliverResult(pick.requestCode, Activity.RESULT_OK, Intent().setData(uri))
    shadowOf(Looper.getMainLooper()).idle()
    idleUntil(180_000) { buttons(a).all { it.isEnabled } }
    return statusText(a)
}
