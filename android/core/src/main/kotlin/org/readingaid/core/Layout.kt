package org.readingaid.core

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/** pipeline/read_aloud.py: order the boxes into lines, crop each, cut lines into words. */
object Layout {
    private fun Quad.x0() = minOf { it.x }; private fun Quad.x1() = maxOf { it.x }
    private fun Quad.y0() = minOf { it.y }; private fun Quad.y1() = maxOf { it.y }

    /** Drop small boxes that sit inside a bigger box's span (stray subscript pieces). */
    fun dropFragments(boxes: List<Quad>): List<Quad> = boxes.filterIndexed { i, q ->
        val (x0, x1, y0, y1) = listOf(q.x0(), q.x1(), q.y0(), q.y1())
        boxes.withIndex().none { (j, o) ->
            if (i == j) return@none false
            val (ox0, ox1, oy0, oy1) = listOf(o.x0(), o.x1(), o.y0(), o.y1())
            val small = (y1 - y0) < 0.6 * (oy1 - oy0) && (x1 - x0) < 0.3 * (ox1 - ox0)
            val near = x0 >= ox0 - 0.1 * (ox1 - ox0) && x1 <= ox1 + 0.1 * (ox1 - ox0) + (oy1 - oy0) &&
                y0 < oy1 + 0.5 * (oy1 - oy0) && y1 > oy0
            small && near
        }
    }

    private fun median(v: List<Double>): Double {
        val s = v.sorted(); val n = s.size
        return if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2
    }

    /** Top to bottom, then left to right within a line. */
    fun orderBoxes(boxes0: List<Quad>): List<List<Quad>> {
        data class It(val ym: Double, val xm: Double, val q: Quad, val h: Double)
        val items = dropFragments(boxes0).map { It(it.sumOf { p -> p.y } / it.size, it.x0(), it, it.y1() - it.y0()) }
            .sortedBy { it.ym }
        val lines = ArrayList<List<Quad>>(); var cur = ArrayList<It>()
        for (it in items) {
            if (cur.isNotEmpty() && abs(it.ym - cur.map { c -> c.ym }.average()) > 0.5 * median(cur.map { c -> c.h })) {
                lines.add(cur.sortedBy { c -> c.xm }.map { c -> c.q }); cur = ArrayList()
            }
            cur.add(it)
        }
        if (cur.isNotEmpty()) lines.add(cur.sortedBy { c -> c.xm }.map { c -> c.q })
        return lines
    }

    /** Straighten one box out of the photo, with 8% extra around it. */
    fun cropQuad(img: RgbImage, q0: Quad, pad: Double = 0.08): RgbImage? {
        val w = max(dist(q0[0], q0[1]), dist(q0[3], q0[2])).toInt()
        val h = max(dist(q0[0], q0[3]), dist(q0[1], q0[2])).toInt()
        if (w < 1 || h < 1) return null
        val cx = q0.sumOf { it.x } / 4; val cy = q0.sumOf { it.y } / 4
        val q = q0.map { Pt(cx + (it.x - cx) * (1 + pad), cy + (it.y - cy) * (1 + pad)) }
        val dst = listOf(Pt(0.0, 0.0), Pt(w.toDouble(), 0.0), Pt(w.toDouble(), h.toDouble()), Pt(0.0, h.toDouble()))
        val out = warpPerspective(img, perspectiveTransform(q, dst), w, h)
        return if (h > 1.5 * w) out.rotate90ccw() else out
    }

    /** cv2 THRESH_OTSU threshold for 8-bit values. */
    fun otsu(g: IntArray): Int {
        val hist = DoubleArray(256); for (v in g) hist[v]++
        val n = g.size.toDouble()
        var mu = 0.0; for (i in 0..255) mu += i * hist[i] / n
        var mu1 = 0.0; var q1 = 0.0; var maxSigma = 0.0; var maxVal = 0
        val eps = 1.1920929e-7
        for (i in 0..255) {
            val p = hist[i] / n
            mu1 *= q1; q1 += p
            val q2 = 1.0 - q1
            if (min(q1, q2) < eps || max(q1, q2) > 1.0 - eps) continue
            mu1 = (mu1 + i * p) / q1
            val mu2 = (mu - q1 * mu1) / q2
            val sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2)
            if (sigma > maxSigma) { maxSigma = sigma; maxVal = i }
        }
        return maxVal
    }

    /** Cut a text-line crop into word crops at gaps clearly wider than the letter gaps. */
    fun splitWords(crop: RgbImage, minGap: Double = 0.14): List<RgbImage> {
        val h = crop.height; val w = crop.width
        val g = crop.gray()
        val t = otsu(g)
        val white = BooleanArray(g.size) { g[it] > t }
        val blackFrac = white.count { !it }.toDouble() / g.size
        val ink = if (blackFrac < 0.5) BooleanArray(g.size) { !white[it] } else white
        val r0 = (h * 0.15).toInt(); val r1 = (h * 0.85).toInt()
        val rows = max(0, r1 - r0)
        val cols = BooleanArray(w) { x ->
            var s = 0; for (y in r0 until r1) if (ink[y * w + x]) s++
            s > max(1.0, 0.02 * rows)
        }
        val runs = ArrayList<Int>(); var run = 0; var seen = false
        for (on in cols) {
            if (on) { if (seen && run > 0) runs.add(run); seen = true; run = 0 } else run++
        }
        val thr = if (runs.isNotEmpty()) max(minGap * h, 2.2 * median(runs.map { it.toDouble() })) else w.toDouble()
        val words = ArrayList<Pair<Int, Int>>(); var start = -1; var gap = 0
        for (x in 0 until w) {
            if (cols[x]) { if (start < 0) start = x; gap = 0 }
            else if (start >= 0) {
                gap++
                if (gap > thr) { words.add(start to x - gap + 1); start = -1; gap = 0 }
            }
        }
        if (start >= 0) {
            var end = w
            while (end > start && !cols[end - 1]) end--
            words.add(start to end)
        }
        val kept = words.filter { (a, b) -> b - a > 0.15 * h }
        if (kept.size <= 1) return listOf(crop)
        val pad = (0.12 * h).toInt()
        return kept.map { (a, b) -> crop.crop(max(0, a - pad), 0, min(w, b + pad), h) }
    }
}
