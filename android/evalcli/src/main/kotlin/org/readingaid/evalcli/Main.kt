package org.readingaid.evalcli

import org.readingaid.core.Models
import org.readingaid.core.Reader
import org.readingaid.core.RgbImage
import java.io.DataInputStream
import java.io.File

/** evalcli MODELS_DIR LANG LIST_FILE: LIST_FILE has one .rgb path per line. */
fun main(args: Array<String>) {
    val (dir, lang, list) = args
    val out = java.io.PrintStream(java.io.FileOutputStream(java.io.FileDescriptor.out), true, "UTF-8")
    val threads = (System.getenv("THREADS") ?: "1").toInt()
    Reader(Models.fromDir(File(dir)), lang, threads).use { rd ->
        for (path in File(list).readLines().filter { it.isNotBlank() }) {
            val img = DataInputStream(File(path).inputStream().buffered()).use { s ->
                val w = s.readInt(); val h = s.readInt()
                val b = ByteArray(w * h * 3); s.readFully(b)
                RgbImage(w, h, IntArray(w * h) { i ->
                    ((b[3 * i].toInt() and 255) shl 16) or ((b[3 * i + 1].toInt() and 255) shl 8) or (b[3 * i + 2].toInt() and 255)
                })
            }
            val r = rd.read(img)
            fun q(s: String) = "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\""
            val lines = r.lines.joinToString(",") { q(it) }
            val segs = r.segments.joinToString(",") { ln -> "[" + ln.joinToString(",") { "[${q(it.text)},${q(it.lang)}]" } + "]" }
            out.println("{\"file\":${q(path)},\"lines\":[$lines],\"segments\":[$segs],\"boxes\":${r.boxes},\"ms_detect\":${r.msDetect},\"ms_read\":${r.msRead}}")
        }
    }
}
