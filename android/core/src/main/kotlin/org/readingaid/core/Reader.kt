package org.readingaid.core

import java.io.File
import kotlin.math.min

/**
 * Photo -> lines of text, each word tagged with the language to speak it in.
 * Same steps and settings as pipeline/read_aloud.py Reader (unclip 1.8, border only
 * when nothing is found, no merging, word splitting on, English routing on).
 */
class Reader(private val models: Models, val lang: String, threads: Int = 2, private val enMin: Double = 0.5) : AutoCloseable {
    private val langInfo = models.languages[lang] ?: error("no models for language $lang")
    private val det = Detector(models.bytes(models.detector), threads)
    private val rec = models.recognizer(langInfo.reader, threads)
    private val en = models.readers["english"]?.let { models.recognizer("english", threads) }

    data class Word(val text: String, val lang: String)
    data class Result(val lines: List<String>, val segments: List<List<Word>>, val boxes: Int, val msDetect: Long, val msRead: Long)

    fun read(photo: RgbImage): Result {
        val t0 = System.currentTimeMillis()
        var img = photo
        if (min(img.width, img.height) < 120) {
            // a tiny photo (often a crop of one word): the text finder misses text this small
            val f = 150.0 / min(img.width, img.height)
            img = resizeCubicCv(img, Math.round(img.width * f).toInt(), Math.round(img.height * f).toInt()).padMedian(0.12)
        }
        var boxes = det.detect(img)
        if (boxes.isEmpty()) {
            // nothing found: often the sign fills the whole photo; add a border and look again
            img = img.padMedian(0.12)
            boxes = det.detect(img)
        }
        val t1 = System.currentTimeMillis()
        val lines = ArrayList<String>(); val segments = ArrayList<List<Word>>()
        for (ln in Layout.orderBoxes(boxes)) {
            val segs = ArrayList<Word>()
            for (q in ln) {
                val crop = Layout.cropQuad(img, q) ?: continue
                for (wc in Layout.splitWords(crop)) {
                    val w = readWord(wc)
                    if (w.text.isNotEmpty()) segs.add(w)
                }
            }
            if (segs.isNotEmpty()) { lines.add(segs.joinToString(" ") { it.text }); segments.add(segs) }
        }
        return Result(lines, segments, boxes.size, t1 - t0, System.currentTimeMillis() - t1)
    }

    private fun readWord(wc: RgbImage): Word {
        val i = rec.read(wc)
        if (en != null) {
            val e = en.read(wc)
            val et = TextClean.cleanupEn(e.text)
            if (et.isNotEmpty() && e.conf >= enMin && e.conf > i.conf) return Word(et, "en")
        }
        return Word(TextClean.cleanup(i.text, lang, langInfo.block), lang)
    }

    override fun close() { det.close(); rec.close(); en?.close() }
}

/** The models folder written by export/export_onnx.py (models.json + .onnx files). */
class Models(private val load: (String) -> ByteArray) {
    data class ReaderInfo(val file: String, val vocab: List<String>, val charsetTest: String, val case: String)
    data class LangInfo(val reader: String, val name: String, val block: Int)

    private val meta = Json.parse(String(load("models.json"), Charsets.UTF_8)) as Map<*, *>
    val detector = ((meta["detector"] as Map<*, *>)["file"]) as String
    val readers: Map<String, ReaderInfo> = (meta["readers"] as Map<*, *>).entries.associate { (k, v) ->
        val m = v as Map<*, *>
        k as String to ReaderInfo(m["file"] as String, (m["vocab"] as List<*>).map { it as String },
            m["charset_test"] as String, m["case"] as String)
    }
    val languages: Map<String, LangInfo> = (meta["languages"] as Map<*, *>).entries
        .filter { (_, v) -> ((v as Map<*, *>)["reader"] as String) in readers }
        .associate { (k, v) ->
            val m = v as Map<*, *>
            k as String to LangInfo(m["reader"] as String, m["name"] as String, (m["block"] as Number).toInt())
        }

    fun bytes(file: String) = load(file)

    fun recognizer(reader: String, threads: Int): Recognizer {
        val r = readers[reader] ?: error("no reader $reader")
        return Recognizer(load(r.file), r.vocab, r.charsetTest, r.case, threads)
    }

    companion object {
        fun fromDir(dir: File) = Models { File(dir, it).readBytes() }
    }
}
