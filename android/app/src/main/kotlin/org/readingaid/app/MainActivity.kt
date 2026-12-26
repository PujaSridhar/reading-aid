package org.readingaid.app

import android.app.Activity
import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.speech.tts.TextToSpeech
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import org.readingaid.core.Models
import org.readingaid.core.Reader
import org.readingaid.core.RgbImage
import java.util.Locale
import java.util.concurrent.Executors

/**
 * One screen: a big "Read a sign" button opens the camera; the photo is read on the phone
 * (no internet) and spoken, each word in its own language's voice. Every control has a
 * spoken label for TalkBack, and the result area announces itself when it changes.
 */
open class MainActivity : Activity(), TextToSpeech.OnInitListener {
    private lateinit var status: TextView
    private lateinit var readButton: Button
    private lateinit var galleryButton: Button
    private lateinit var langButton: Button
    private var tts: TextToSpeech? = null
    private var ttsState = TTS_STARTING
    private var pendingSpeech: List<Pair<String, String>>? = null
    private val worker = Executors.newSingleThreadExecutor()
    private var models: Models? = null
    private var reader: Reader? = null
    private var readerLang: String? = null
    private var langs: List<String> = emptyList()
    private var lang = "kn"
    private var photoUri: Uri? = null
    private var utterance = 0

    @Deprecated("Activity results without androidx")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        when (requestCode) {
            TAKE -> {
                val uri = photoUri
                if (resultCode == RESULT_OK && uri != null) readPhoto(uri, deleteAfter = true)
                else { uri?.let { contentResolver.delete(it, null, null) }; say("No photo was taken.") }
            }
            PICK -> data?.data?.let { readPhoto(it, deleteAfter = false) }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildScreen()
        try {
            val m = Models { name -> modelBytes(name) }
            models = m
            langs = m.languages.keys.toList()
        } catch (e: Exception) {
            say("The reading models are missing from this build of the app.")
            readButton.isEnabled = false; galleryButton.isEnabled = false
        }
        val saved = getPreferences(MODE_PRIVATE).getString("lang", null)
        lang = if (saved != null && saved in langs) saved else langs.firstOrNull() ?: "kn"
        updateLangButton()
        tts = TextToSpeech(this, this)
    }

    /** The model files ship inside the app; the desktop test (android/robotest) reads them from a folder. */
    protected open fun modelBytes(name: String): ByteArray = assets.open("models/$name").use { it.readBytes() }

    private fun dp(v: Float) = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, resources.displayMetrics).toInt()

    private fun buildScreen() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16f), dp(24f), dp(16f), dp(16f))
        }
        readButton = Button(this).apply {
            text = "Read a sign"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 34f)
            contentDescription = "Read a sign. Opens the camera, then reads the text aloud."
            setOnClickListener { capture() }
        }
        root.addView(readButton, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 3f))
        langButton = Button(this).apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 22f)
            setOnClickListener { nextLanguage() }
        }
        root.addView(langButton, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f).apply {
            topMargin = dp(12f)
        })
        galleryButton = Button(this).apply {
            text = "Read a saved photo"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 22f)
            contentDescription = "Read a saved photo from the gallery."
            setOnClickListener {
                @Suppress("DEPRECATION")
                startActivityForResult(Intent(Intent.ACTION_GET_CONTENT).setType("image/*"), PICK)
            }
        }
        root.addView(galleryButton, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f).apply {
            topMargin = dp(12f)
        })
        status = TextView(this).apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 24f)
            gravity = Gravity.START
            // Not a live region: the app speaks every message itself, and TalkBack reading the
            // same text at the same time would talk over it.
            text = "Point the camera at a sign, about an arm's length away."
        }
        val scroll = ScrollView(this).apply { addView(status) }
        root.addView(scroll, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 2f).apply {
            topMargin = dp(16f)
        })
        setContentView(root)
    }

    private fun langName(code: String) = models?.languages?.get(code)?.name ?: code

    private fun updateLangButton() {
        langButton.text = "Language: ${langName(lang)}"
        langButton.contentDescription = "Language: ${langName(lang)}. Tap to change."
    }

    private fun nextLanguage() {
        if (langs.isEmpty()) return
        lang = langs[(langs.indexOf(lang) + 1) % langs.size]
        getPreferences(MODE_PRIVATE).edit().putString("lang", lang).apply()
        updateLangButton()
    }

    /** The camera app saves the photo into a new gallery entry, which is deleted once read. */
    private fun capture() {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "reading-aid-${System.currentTimeMillis()}.jpg")
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/Reading Aid")
        }
        val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
        if (uri == null) { say("The phone wouldn't let the app save a photo."); return }
        photoUri = uri
        val intent = Intent(MediaStore.ACTION_IMAGE_CAPTURE)
            .putExtra(MediaStore.EXTRA_OUTPUT, uri)
            .addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION)
        try {
            @Suppress("DEPRECATION")
            startActivityForResult(intent, TAKE)
        } catch (e: Exception) {
            contentResolver.delete(uri, null, null)
            say("No camera app was found on this phone.")
        }
    }

    private fun setBusy(busy: Boolean) {
        readButton.isEnabled = !busy; galleryButton.isEnabled = !busy; langButton.isEnabled = !busy
    }

    private fun show(msg: String) { status.text = msg }

    /** Show a message and say it aloud in English. */
    private fun say(msg: String) { show(msg); speak(listOf(msg to "en")) }

    private fun readPhoto(uri: Uri, deleteAfter: Boolean) {
        val m = models ?: return
        setBusy(true)
        show("Reading…")
        if (ttsState != TTS_FAILED) speak(listOf("Reading." to "en"))
        val language = lang
        worker.execute {
            try {
                val img = try { loadImage(uri) } finally { if (deleteAfter) contentResolver.delete(uri, null, null) }
                if (readerLang != language) {
                    reader?.close()
                    reader = Reader(m, language, threads = 4)
                    readerLang = language
                }
                val r = reader!!.read(img)
                runOnUiThread { showResult(r); setBusy(false) }
            } catch (e: Throwable) {
                runOnUiThread {
                    show("Sorry, something went wrong reading that photo. (${e.message})")
                    speak(listOf("Sorry, something went wrong reading that photo." to "en"))
                    setBusy(false)
                }
            }
        }
    }

    /** Decode at most about 2000 pixels on the long side (the reader shrinks larger photos anyway), turned upright. */
    private fun loadImage(uri: Uri): RgbImage {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)!!.use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= 2000) sample *= 2
        val opts = BitmapFactory.Options().apply { inSampleSize = sample; inPreferredConfig = Bitmap.Config.ARGB_8888 }
        var bmp = contentResolver.openInputStream(uri)!!.use { BitmapFactory.decodeStream(it, null, opts) }
            ?: throw IllegalStateException("could not open the photo")
        val orientation = contentResolver.openInputStream(uri)!!.use {
            ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
        }
        val degrees = when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> 90f
            ExifInterface.ORIENTATION_ROTATE_180 -> 180f
            ExifInterface.ORIENTATION_ROTATE_270 -> 270f
            else -> 0f
        }
        if (degrees != 0f) {
            val mx = Matrix().apply { postRotate(degrees) }
            bmp = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, mx, true)
        }
        val px = IntArray(bmp.width * bmp.height)
        bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        return RgbImage.fromArgb(bmp.width, bmp.height, px)
    }

    private fun showResult(r: Reader.Result) {
        if (r.lines.isEmpty()) {
            val msg = "I couldn't find any text. Try again a little further away, with the sign filling most of the picture."
            show(msg); speak(listOf(msg to "en")); return
        }
        show(r.lines.joinToString("\n"))
        // one utterance per run of words in the same language, a short pause between lines
        val parts = ArrayList<Pair<String, String>>()
        for (line in r.segments) {
            var cur = StringBuilder(); var curLang = ""
            for (w in line) {
                if (w.lang != curLang && cur.isNotEmpty()) { parts.add(cur.toString() to curLang); cur = StringBuilder() }
                curLang = w.lang
                if (cur.isNotEmpty()) cur.append(' ')
                cur.append(w.text)
            }
            if (cur.isNotEmpty()) parts.add(cur.toString() to curLang)
            parts.add("" to "pause")
        }
        speak(parts)
    }

    private fun locale(code: String) = if (code == "en") Locale("en", "IN") else Locale(code, "IN")

    private fun speak(parts: List<Pair<String, String>>) {
        val t = tts
        when {
            ttsState == TTS_STARTING -> { pendingSpeech = parts; return }   // spoken once the voice is ready
            t == null || ttsState == TTS_FAILED -> { noSpeechNote(); return }
        }
        t!!.stop()
        val missing = LinkedHashSet<String>()
        for ((text, code) in parts) {
            if (code == "pause") { t.playSilentUtterance(400, TextToSpeech.QUEUE_ADD, "u${utterance++}"); continue }
            val loc = locale(code)
            if (t.isLanguageAvailable(loc) < TextToSpeech.LANG_AVAILABLE) { missing.add(code); continue }
            t.setLanguage(loc)
            t.speak(text, TextToSpeech.QUEUE_ADD, null, "u${utterance++}")
        }
        if (missing.isNotEmpty()) {
            val names = missing.joinToString(" and ") { if (it == "en") "English" else langName(it) }
            val msg = "The $names voice isn't installed on this phone. You can add it in Settings, under Text-to-speech output."
            show(status.text.toString() + "\n\n" + msg)
            t.setLanguage(Locale.ENGLISH)
            t.speak(msg, TextToSpeech.QUEUE_ADD, null, "u${utterance++}")
        }
    }

    companion object {
        private const val TAKE = 1; private const val PICK = 2
        private const val TTS_STARTING = 0; private const val TTS_READY = 1; private const val TTS_FAILED = 2
    }

    override fun onInit(result: Int) {
        runOnUiThread {
            if (result == TextToSpeech.SUCCESS) {
                ttsState = TTS_READY
                pendingSpeech?.let { pendingSpeech = null; speak(it) }
            } else {
                ttsState = TTS_FAILED
                if (pendingSpeech != null) { pendingSpeech = null; noSpeechNote() }
            }
        }
    }

    /** With no working voice, add a note under the text and let TalkBack, if it is on, read it all. */
    private fun noSpeechNote() {
        val msg = "Speech isn't working on this phone, so I can't read aloud. Check Settings, under Text-to-speech output."
        val cur = status.text.toString()
        if (!cur.contains(msg)) show(if (cur.isBlank()) msg else "$cur\n\n$msg")
        status.announceForAccessibility(status.text)
    }

    override fun onDestroy() {
        tts?.shutdown()
        worker.execute { reader?.close() }
        worker.shutdown()
        super.onDestroy()
    }
}
