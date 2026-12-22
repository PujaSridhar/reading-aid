package org.readingaid.core

import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * An RGB picture, one Int per pixel (0xRRGGBB), row by row. Android Bitmap.getPixels gives
 * the same layout (with an alpha byte that is ignored here).
 *
 * Every resize and warp below copies what the Python pipeline used, so the phone reads
 * the same crops the harness scored: OpenCV for the text finder and box cropping, Pillow
 * for the reader's 128x32 input.
 */
class RgbImage(val width: Int, val height: Int, val px: IntArray = IntArray(width * height)) {
    init { require(px.size == width * height) }

    fun r(x: Int, y: Int) = (px[y * width + x] shr 16) and 255
    fun g(x: Int, y: Int) = (px[y * width + x] shr 8) and 255
    fun b(x: Int, y: Int) = px[y * width + x] and 255

    fun crop(x0: Int, y0: Int, x1: Int, y1: Int): RgbImage {
        val w = x1 - x0; val h = y1 - y0
        val out = IntArray(w * h)
        for (y in 0 until h) System.arraycopy(px, (y0 + y) * width + x0, out, y * w, w)
        return RgbImage(w, h, out)
    }

    /** numpy/cv2 ROTATE_90_COUNTERCLOCKWISE */
    fun rotate90ccw(): RgbImage {
        val out = IntArray(px.size)
        // new (x', y') = (y, width - 1 - x)
        for (y in 0 until height) for (x in 0 until width) out[(width - 1 - x) * height + y] = px[y * width + x]
        return RgbImage(height, width, out)
    }

    /** Pillow's convert("L"): L = R*299/1000 + G*587/1000 + B*114/1000 */
    fun gray(): IntArray = IntArray(px.size) {
        val p = px[it]
        (((p shr 16) and 255) * 19595 + ((p shr 8) and 255) * 38470 + (p and 255) * 7471 + 0x8000) shr 16
    }

    /** A plain border of the median edge colour on every side (pipeline pad_image). */
    fun padMedian(frac: Double): RgbImage {
        val p = (frac * max(width, height)).toInt()
        val edge = ArrayList<Int>()
        for (x in 0 until width) { edge.add(px[x]); edge.add(px[(height - 1) * width + x]) }
        for (y in 0 until height) { edge.add(px[y * width]); edge.add(px[y * width + width - 1]) }
        val col = IntArray(3) { c ->
            val s = edge.map { (it shr (16 - 8 * c)) and 255 }.sorted()
            val n = s.size
            (if (n % 2 == 1) s[n / 2].toDouble() else (s[n / 2 - 1] + s[n / 2]) / 2.0).toInt()
        }
        return border(p, p, p, p, (col[0] shl 16) or (col[1] shl 8) or col[2])
    }

    fun border(top: Int, bottom: Int, left: Int, right: Int, color: Int): RgbImage {
        val w = width + left + right; val h = height + top + bottom
        val out = IntArray(w * h) { color }
        for (y in 0 until height) System.arraycopy(px, y * width, out, (y + top) * w + left, width)
        return RgbImage(w, h, out)
    }

    companion object {
        fun fromArgb(width: Int, height: Int, argb: IntArray) =
            RgbImage(width, height, IntArray(argb.size) { argb[it] and 0xFFFFFF })
    }
}

private fun clamp8(v: Double) = min(255, max(0, v.roundToInt()))
private fun pack(r: Int, g: Int, b: Int) = (r shl 16) or (g shl 8) or b

/** cv2.resize, INTER_LINEAR (half-pixel centres, edge pixels repeated). */
fun resizeLinear(src: RgbImage, w: Int, h: Int): RgbImage {
    val out = IntArray(w * h)
    val sx = src.width.toDouble() / w; val sy = src.height.toDouble() / h
    val x0 = IntArray(w); val x1 = IntArray(w); val fx = DoubleArray(w)
    for (x in 0 until w) {
        var f = (x + 0.5) * sx - 0.5
        var i = floor(f).toInt(); var t = f - i
        if (i < 0) { i = 0; t = 0.0 }
        if (i >= src.width - 1) { i = src.width - 1; t = 0.0 }
        x0[x] = i; x1[x] = min(i + 1, src.width - 1); fx[x] = t
    }
    for (y in 0 until h) {
        var f = (y + 0.5) * sy - 0.5
        var j = floor(f).toInt(); var t = f - j
        if (j < 0) { j = 0; t = 0.0 }
        if (j >= src.height - 1) { j = src.height - 1; t = 0.0 }
        val j1 = min(j + 1, src.height - 1)
        for (x in 0 until w) {
            val a = src.px[j * src.width + x0[x]]; val b = src.px[j * src.width + x1[x]]
            val c = src.px[j1 * src.width + x0[x]]; val d = src.px[j1 * src.width + x1[x]]
            var res = 0
            for (s in intArrayOf(16, 8, 0)) {
                val top = ((a shr s) and 255) * (1 - fx[x]) + ((b shr s) and 255) * fx[x]
                val bot = ((c shr s) and 255) * (1 - fx[x]) + ((d shr s) and 255) * fx[x]
                res = res or (clamp8(top * (1 - t) + bot * t) shl s)
            }
            out[y * w + x] = res
        }
    }
    return RgbImage(w, h, out)
}

/** cv2.resize, INTER_CUBIC (a = -0.75), for enlarging tiny photos. */
fun resizeCubicCv(src: RgbImage, w: Int, h: Int): RgbImage {
    fun k(x: Double): Double {
        val a = -0.75; val ax = abs(x)
        return if (ax <= 1) ((a + 2) * ax - (a + 3)) * ax * ax + 1
        else if (ax < 2) ((a * ax - 5 * a) * ax + 8 * a) * ax - 4 * a else 0.0
    }
    val out = IntArray(w * h)
    val sx = src.width.toDouble() / w; val sy = src.height.toDouble() / h
    for (y in 0 until h) {
        val fy = (y + 0.5) * sy - 0.5; val iy = floor(fy).toInt(); val ty = fy - iy
        for (x in 0 until w) {
            val fx = (x + 0.5) * sx - 0.5; val ix = floor(fx).toInt(); val tx = fx - ix
            val acc = DoubleArray(3)
            for (m in -1..2) {
                val yy = min(src.height - 1, max(0, iy + m)); val wy = k(m - ty)
                for (n in -1..2) {
                    val xx = min(src.width - 1, max(0, ix + n)); val wgt = wy * k(n - tx)
                    val p = src.px[yy * src.width + xx]
                    acc[0] += wgt * ((p shr 16) and 255); acc[1] += wgt * ((p shr 8) and 255); acc[2] += wgt * (p and 255)
                }
            }
            out[y * w + x] = pack(clamp8(acc[0]), clamp8(acc[1]), clamp8(acc[2]))
        }
    }
    return RgbImage(w, h, out)
}

/**
 * Pillow's Image.resize(BICUBIC): a = -0.5, widened when shrinking (antialias), horizontal
 * pass then vertical, rounding to 8 bits in between, as Pillow does. torchvision's
 * Resize on a PIL image (the reader's input) calls exactly this.
 */
fun resizePilBicubic(src: RgbImage, w: Int, h: Int): RgbImage {
    fun k(x: Double): Double {
        val a = -0.5; val ax = abs(x)
        return if (ax < 1) ((a + 2) * ax - (a + 3)) * ax * ax + 1
        else if (ax < 2) (((ax - 5) * ax + 8) * ax - 4) * a else 0.0
    }
    class Coeffs(val start: IntArray, val n: IntArray, val w: Array<DoubleArray>)
    fun coeffs(inSize: Int, outSize: Int): Coeffs {
        val scale = inSize.toDouble() / outSize
        val fscale = max(1.0, scale)
        val support = 2.0 * fscale
        val st = IntArray(outSize); val nn = IntArray(outSize)
        val ws = Array(outSize) { DoubleArray(0) }
        for (o in 0 until outSize) {
            val center = (o + 0.5) * scale
            var x0 = (center - support + 0.5).toInt(); if (x0 < 0) x0 = 0
            var x1 = (center + support + 0.5).toInt(); if (x1 > inSize) x1 = inSize
            val ww = DoubleArray(x1 - x0)
            var tot = 0.0
            for (i in x0 until x1) { val v = k((i - center + 0.5) / fscale); ww[i - x0] = v; tot += v }
            if (tot != 0.0) for (i in ww.indices) ww[i] /= tot
            st[o] = x0; nn[o] = x1 - x0; ws[o] = ww
        }
        return Coeffs(st, nn, ws)
    }
    // horizontal
    val ch = coeffs(src.width, w)
    val tmp = IntArray(w * src.height)
    for (y in 0 until src.height) for (x in 0 until w) {
        var r = 0.0; var g = 0.0; var b = 0.0
        val s = ch.start[x]; val ww = ch.w[x]
        for (i in ww.indices) {
            val p = src.px[y * src.width + s + i]
            r += ww[i] * ((p shr 16) and 255); g += ww[i] * ((p shr 8) and 255); b += ww[i] * (p and 255)
        }
        tmp[y * w + x] = pack(clamp8(r), clamp8(g), clamp8(b))
    }
    val cv = coeffs(src.height, h)
    val out = IntArray(w * h)
    for (y in 0 until h) {
        val s = cv.start[y]; val ww = cv.w[y]
        for (x in 0 until w) {
            var r = 0.0; var g = 0.0; var b = 0.0
            for (i in ww.indices) {
                val p = tmp[(s + i) * w + x]
                r += ww[i] * ((p shr 16) and 255); g += ww[i] * ((p shr 8) and 255); b += ww[i] * (p and 255)
            }
            out[y * w + x] = pack(clamp8(r), clamp8(g), clamp8(b))
        }
    }
    return RgbImage(w, h, out)
}

/**
 * cv2.warpPerspective(src, M, (w, h), INTER_LINEAR, BORDER_REPLICATE): M maps source to
 * destination, so each destination pixel samples the source at inverse(M) * (x, y, 1).
 */
fun warpPerspective(src: RgbImage, m: DoubleArray, w: Int, h: Int): RgbImage {
    val inv = invert3(m)
    val out = IntArray(w * h)
    for (y in 0 until h) for (x in 0 until w) {
        val d = inv[6] * x + inv[7] * y + inv[8]
        val sx = (inv[0] * x + inv[1] * y + inv[2]) / d
        val sy = (inv[3] * x + inv[4] * y + inv[5]) / d
        val ix = floor(sx).toInt(); val iy = floor(sy).toInt()
        val tx = sx - ix; val ty = sy - iy
        fun at(xx: Int, yy: Int) = src.px[min(src.height - 1, max(0, yy)) * src.width + min(src.width - 1, max(0, xx))]
        val a = at(ix, iy); val b = at(ix + 1, iy); val c = at(ix, iy + 1); val e = at(ix + 1, iy + 1)
        var res = 0
        for (s in intArrayOf(16, 8, 0)) {
            val top = ((a shr s) and 255) * (1 - tx) + ((b shr s) and 255) * tx
            val bot = ((c shr s) and 255) * (1 - tx) + ((e shr s) and 255) * tx
            res = res or (clamp8(top * (1 - ty) + bot * ty) shl s)
        }
        out[y * w + x] = res
    }
    return RgbImage(w, h, out)
}
