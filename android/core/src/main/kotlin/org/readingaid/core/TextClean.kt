package org.readingaid.core

import java.text.Normalizer

/** bench/textutil.py, word for word: norm, cleanup (per language), cleanup_en. */
object TextClean {
    private val ZW = setOf('\u200c', '\u200d', '\ufeff')

    fun norm(s: String): String {
        val n = Normalizer.normalize(s, Normalizer.Form.NFC).filter { it !in ZW }
        return n.split(Regex("\\s+")).filter { it.isNotEmpty() }.joinToString(" ")
    }

    private fun u(c: Int) = "\\u%04x".format(c)

    fun cleanup(s0: String, lang: String, block: Int): String {
        fun c(lo: Int, hi: Int) = "${u(block + lo)}-${u(block + hi)}"
        val letter = "[${c(0x00, 0x65)}${c(0x70, 0x7F)}]"
        val signs = "[${c(0x01, 0x03)}${c(0x3C, 0x3C)}${c(0x3E, 0x4D)}${c(0x55, 0x57)}${c(0x62, 0x63)}]"
        val zero = (block + 0x66).toChar().toString()
        val anusvara = (block + 0x02).toChar().toString()
        val anyc = "[${c(0x00, 0x7F)}]"
        var s = norm(s0)
        if (lang == "kn") {
            s = Regex("([\\u0c95-\\u0cb9](?:\\u0ccd[\\u0c95-\\u0cb9])*)([\\u0cbe-\\u0ccc\\u0cd5\\u0cd6]*)(\\u0ccd?)\\u0cef")
                .replace(s, "\u0cb0\u0ccd$1$2$3")
        }
        if (lang != "ta") s = Regex("(?<=$letter)${Regex.escape(zero)}").replace(s, anusvara)
        val anyRe = Regex("(?U)($anyc|\\w)")
        val letterRe = Regex(letter)
        val signsRe = Regex("$signs+")
        return s.split(" ").filter { it.isNotEmpty() }
            .filter { t -> anyRe.containsMatchIn(t) && !(t.length == 1 && !letterRe.containsMatchIn(t) && !t[0].isDigit()) }
            .filter { t -> !signsRe.matches(t) }
            .joinToString(" ")
    }

    fun cleanupEn(s: String): String {
        val t = Regex("[^A-Za-z0-9.&'/-]").replace(s, " ")
        return t.split(Regex("\\s+")).filter { it.isNotEmpty() }
            .map { w -> w.trim('.', '-', '/', '\'').ifEmpty { w } }
            .filter { Regex("[A-Za-z0-9]").containsMatchIn(it) }
            .joinToString(" ")
    }
}
