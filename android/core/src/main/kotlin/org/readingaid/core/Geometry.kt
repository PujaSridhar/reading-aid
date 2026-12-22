package org.readingaid.core

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/** A point; boxes are four of them: top-left, top-right, bottom-right, bottom-left. */
data class Pt(val x: Double, val y: Double)

typealias Quad = List<Pt>

/** Andrew's monotone chain; points in counter-clockwise order, no repeats. */
fun convexHull(pts: List<Pt>): List<Pt> {
    val p = pts.distinct().sortedWith(compareBy({ it.x }, { it.y }))
    if (p.size <= 2) return p
    fun cross(o: Pt, a: Pt, b: Pt) = (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
    val lower = ArrayList<Pt>()
    for (q in p) { while (lower.size >= 2 && cross(lower[lower.size - 2], lower.last(), q) <= 0) lower.removeAt(lower.size - 1); lower.add(q) }
    val upper = ArrayList<Pt>()
    for (q in p.asReversed()) { while (upper.size >= 2 && cross(upper[upper.size - 2], upper.last(), q) <= 0) upper.removeAt(upper.size - 1); upper.add(q) }
    lower.removeAt(lower.size - 1); upper.removeAt(upper.size - 1)
    return lower + upper
}

/** cv2.minAreaRect + cv2.boxPoints: the four corners and the (width, height) of the rectangle. */
class RotRect(val corners: List<Pt>, val w: Double, val h: Double) {
    val minSide get() = min(w, h)
}

fun minAreaRect(pts: List<Pt>): RotRect {
    val hull = convexHull(pts)
    if (hull.size == 1) return RotRect(List(4) { hull[0] }, 0.0, 0.0)
    if (hull.size == 2) {
        val (a, b) = hull
        return RotRect(listOf(a, b, b, a), hypot(b.x - a.x, b.y - a.y), 0.0)
    }
    var best = Double.MAX_VALUE
    var out: RotRect? = null
    for (i in hull.indices) {
        val a = hull[i]; val b = hull[(i + 1) % hull.size]
        val len = hypot(b.x - a.x, b.y - a.y)
        if (len == 0.0) continue
        val ux = (b.x - a.x) / len; val uy = (b.y - a.y) / len // edge direction
        val vx = -uy; val vy = ux                             // normal
        var minU = Double.MAX_VALUE; var maxU = -Double.MAX_VALUE
        var minV = Double.MAX_VALUE; var maxV = -Double.MAX_VALUE
        for (q in hull) {
            val u = (q.x - a.x) * ux + (q.y - a.y) * uy
            val v = (q.x - a.x) * vx + (q.y - a.y) * vy
            minU = min(minU, u); maxU = max(maxU, u); minV = min(minV, v); maxV = max(maxV, v)
        }
        val area = (maxU - minU) * (maxV - minV)
        if (area < best - 1e-9) {
            best = area
            fun c(u: Double, v: Double) = Pt(a.x + u * ux + v * vx, a.y + u * uy + v * vy)
            out = RotRect(listOf(c(minU, minV), c(maxU, minV), c(maxU, maxV), c(minU, maxV)), maxU - minU, maxV - minV)
        }
    }
    return out!!
}

/** rapidocr get_mini_boxes: corners ordered from the leftmost points. */
fun miniBox(r: RotRect): Quad {
    val p = r.corners.sortedBy { it.x }
    val (i1, i4) = if (p[1].y > p[0].y) 0 to 1 else 1 to 0
    val (i2, i3) = if (p[3].y > p[2].y) 2 to 3 else 3 to 2
    return listOf(p[i1], p[i2], p[i3], p[i4])
}

/** rapidocr order_points_clockwise (imutils): tl, tr, br, bl. */
fun orderClockwise(q: Quad): Quad {
    val xs = q.sortedBy { it.x }
    val left = xs.take(2).sortedBy { it.y }; val right = xs.drop(2).sortedBy { it.y }
    return listOf(left[0], right[0], right[1], left[1])
}

/** The pipeline's _order_pts: by x+y and y-x. */
fun orderBySums(q: List<Pt>): Quad {
    val s = q.map { it.x + it.y }; val d = q.map { it.y - it.x }
    return listOf(q[s.indexOf(s.min())], q[d.indexOf(d.min())], q[s.indexOf(s.max())], q[d.indexOf(d.max())])
}

fun dist(a: Pt, b: Pt) = hypot(a.x - b.x, a.y - b.y)

/** Mean of map values inside a polygon (rapidocr box_score_fast with cv2.fillPoly). */
fun meanInPolygon(map: FloatArray, w: Int, h: Int, poly: Quad): Double {
    val xmin = min(w - 1, max(0, floor(poly.minOf { it.x }).toInt()))
    val xmax = min(w - 1, max(0, ceil(poly.maxOf { it.x }).toInt()))
    val ymin = min(h - 1, max(0, floor(poly.minOf { it.y }).toInt()))
    val ymax = min(h - 1, max(0, ceil(poly.maxOf { it.y }).toInt()))
    // integer vertices relative to the box, as the int32 cast in rapidocr does
    val v = poly.map { Pt((it.x - xmin).toInt().toDouble(), (it.y - ymin).toInt().toDouble()) }
    var sum = 0.0; var n = 0
    for (yy in 0..(ymax - ymin)) {
        var lo = Double.MAX_VALUE; var hi = -Double.MAX_VALUE
        for (i in v.indices) {
            val a = v[i]; val b = v[(i + 1) % v.size]
            if (a.y == b.y) {
                if (abs(a.y - yy) < 1e-9) { lo = min(lo, min(a.x, b.x)); hi = max(hi, max(a.x, b.x)) }
                continue
            }
            if (yy < min(a.y, b.y) || yy > max(a.y, b.y)) continue
            val x = a.x + (yy - a.y) * (b.x - a.x) / (b.y - a.y)
            lo = min(lo, x); hi = max(hi, x)
        }
        if (lo > hi) continue
        val x0 = max(0, Math.round(lo).toInt()); val x1 = min(xmax - xmin, Math.round(hi).toInt())
        for (xx in x0..x1) { sum += map[(ymin + yy) * w + xmin + xx]; n++ }
    }
    return if (n == 0) 0.0 else sum / n
}

/** cv2.getPerspectiveTransform: 3x3 matrix (row-major) taking src corners to dst corners. */
fun perspectiveTransform(src: List<Pt>, dst: List<Pt>): DoubleArray {
    val a = Array(8) { DoubleArray(9) }
    for (i in 0 until 4) {
        val (x, y) = src[i]; val (u, v) = dst[i]
        a[i] = doubleArrayOf(x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u, u)
        a[i + 4] = doubleArrayOf(0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v, v)
    }
    for (c in 0 until 8) {
        var p = c
        for (r in c + 1 until 8) if (abs(a[r][c]) > abs(a[p][c])) p = r
        val t = a[c]; a[c] = a[p]; a[p] = t
        for (r in 0 until 8) if (r != c) {
            val f = a[r][c] / a[c][c]
            for (k in c..8) a[r][k] -= f * a[c][k]
        }
    }
    val s = DoubleArray(9) { if (it < 8) a[it][8] / a[it][it] else 1.0 }
    return s
}

fun invert3(m: DoubleArray): DoubleArray {
    val (a, b, c, d, e) = m; val f = m[5]; val g = m[6]; val h = m[7]; val i = m[8]
    val A = e * i - f * h; val B = -(d * i - f * g); val C = d * h - e * g
    val det = a * A + b * B + c * C
    return doubleArrayOf(
        A / det, -(b * i - c * h) / det, (b * f - c * e) / det,
        B / det, (a * i - c * g) / det, -(a * f - c * d) / det,
        C / det, -(a * h - b * g) / det, (a * e - b * d) / det,
    )
}
