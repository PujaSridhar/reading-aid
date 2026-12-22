package org.readingaid.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * The PP-OCRv6 text finder with rapidocr's settings (limit_type min 736, thresh 0.3,
 * box_thresh 0.5, 2x2 dilation, fast box score) and the pipeline's unclip ratio 1.8.
 */
class Detector(model: ByteArray, threads: Int = 2, private val unclip: Double = 1.8) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession = env.createSession(model, OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(threads)
    })
    private val input = session.inputNames.first()

    /** Text boxes in the coordinates of [img]. */
    fun detect(img: RgbImage): List<Quad> {
        // rapidocr preprocess_img: longest side at most 2000, shortest at least 30
        var work = img
        var ratioW = 1.0; var ratioH = 1.0
        if (max(img.width, img.height) > 2000) {
            val r = 2000.0 / max(img.width, img.height)
            work = resizeLinear(img, round32(img.width * r), round32(img.height * r))
        } else if (min(img.width, img.height) < 30) {
            val r = 30.0 / min(img.width, img.height)
            work = resizeLinear(img, round32(img.width * r), round32(img.height * r))
        }
        ratioW = img.width.toDouble() / work.width; ratioH = img.height.toDouble() / work.height
        // vertical padding for very flat or very short pictures
        var top = 0
        if (work.height <= 30 || work.width.toDouble() / work.height > 8) {
            val newH = max((work.width / 8.0).toInt(), 30) * 2
            top = (kotlin.math.abs(newH - work.height) / 2.0).toInt()
            work = work.border(top, top, 0, 0, 0)
        }
        val boxes = run(work)
        return boxes.map { q ->
            q.map { p ->
                val x = min(img.width.toDouble(), max(0.0, p.x * ratioW))
                val y = min(img.height.toDouble(), max(0.0, (p.y - top) * ratioH))
                Pt(x, y)
            }
        }
    }

    private fun round32(v: Double) = max(32, (v.toInt() / 32.0).roundToInt() * 32)

    private fun run(img: RgbImage): List<Quad> {
        val (h, w) = img.height to img.width
        val ratio = if (min(h, w) < 736) 736.0 / min(h, w) else 1.0
        val rh = max(32, ((h * ratio).toInt() / 32.0).roundToInt() * 32)
        val rw = max(32, ((w * ratio).toInt() / 32.0).roundToInt() * 32)
        val r = resizeLinear(img, rw, rh)
        val buf = FloatBuffer.allocate(3 * rh * rw)
        val plane = rh * rw
        for (i in 0 until plane) {
            val p = r.px[i]
            buf.put(i, (((p shr 16) and 255) / 255f - 0.5f) / 0.5f)
            buf.put(plane + i, (((p shr 8) and 255) / 255f - 0.5f) / 0.5f)
            buf.put(2 * plane + i, ((p and 255) / 255f - 0.5f) / 0.5f)
        }
        val prob: FloatArray
        OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, rh.toLong(), rw.toLong())).use { t ->
            session.run(mapOf(input to t)).use { out ->
                val o = out[0] as OnnxTensor
                val fb = o.floatBuffer
                prob = FloatArray(fb.remaining()); fb.get(prob)
            }
        }
        return boxesFromMap(prob, rw, rh, w, h)
    }

    private fun boxesFromMap(prob: FloatArray, mw: Int, mh: Int, destW: Int, destH: Int): List<Quad> {
        val bin = BooleanArray(prob.size) { prob[it] > 0.3f }
        // cv2.dilate with a 2x2 kernel: a pixel is on if it or its left, upper or upper-left neighbour is
        val dil = BooleanArray(bin.size)
        for (y in 0 until mh) for (x in 0 until mw) {
            dil[y * mw + x] = bin[y * mw + x] || (x > 0 && bin[y * mw + x - 1]) ||
                (y > 0 && bin[(y - 1) * mw + x]) || (x > 0 && y > 0 && bin[(y - 1) * mw + x - 1])
        }
        val label = IntArray(dil.size)
        val out = ArrayList<Quad>()
        var next = 0
        val stack = IntArray(dil.size)
        for (start in dil.indices) {
            if (!dil[start] || label[start] != 0) continue
            next++
            if (next > 1000) break
            // 8-connected component; keep each row's leftmost and rightmost pixel (same hull as the contour)
            val rowMin = HashMap<Int, Int>(); val rowMax = HashMap<Int, Int>()
            var sp = 0; stack[sp++] = start; label[start] = next
            while (sp > 0) {
                val i = stack[--sp]; val x = i % mw; val y = i / mw
                rowMin[y] = min(rowMin[y] ?: x, x); rowMax[y] = max(rowMax[y] ?: x, x)
                for (dy in -1..1) for (dx in -1..1) {
                    val xx = x + dx; val yy = y + dy
                    if (xx < 0 || yy < 0 || xx >= mw || yy >= mh) continue
                    val j = yy * mw + xx
                    if (dil[j] && label[j] == 0) { label[j] = next; stack[sp++] = j }
                }
            }
            val pts = ArrayList<Pt>()
            for ((y, x0) in rowMin) { pts.add(Pt(x0.toDouble(), y.toDouble())); pts.add(Pt(rowMax[y]!!.toDouble(), y.toDouble())) }
            val rect = minAreaRect(pts)
            if (rect.minSide < 3) continue
            val box = miniBox(rect)
            if (meanInPolygon(prob, mw, mh, box) < 0.5) continue
            // unclip: grow each side by area * ratio / perimeter
            val d = rect.w * rect.h * unclip / (2 * (rect.w + rect.h))
            val grown = growRect(rect, d)
            if (grown.minSide < 5) continue
            val scaled = miniBox(grown).map {
                Pt(min(destW.toDouble(), max(0.0, Math.round(it.x / mw * destW).toDouble())),
                   min(destH.toDouble(), max(0.0, Math.round(it.y / mh * destH).toDouble())))
            }
            // filter_det_res
            val q = orderClockwise(scaled).map {
                Pt(min(max(it.x, 0.0), destW - 1.0).toInt().toDouble(), min(max(it.y, 0.0), destH - 1.0).toInt().toDouble())
            }
            if (dist(q[0], q[1]).toInt() <= 3 || dist(q[0], q[3]).toInt() <= 3) continue
            out.add(q)
        }
        return out
    }

    private fun growRect(r: RotRect, d: Double): RotRect {
        val c = r.corners
        val cx = c.sumOf { it.x } / 4; val cy = c.sumOf { it.y } / 4
        val ux = (c[1].x - c[0].x); val uy = (c[1].y - c[0].y)
        val vx = (c[3].x - c[0].x); val vy = (c[3].y - c[0].y)
        val lu = kotlin.math.hypot(ux, uy); val lv = kotlin.math.hypot(vx, vy)
        val nu = if (lu > 0) Pt(ux / lu, uy / lu) else Pt(1.0, 0.0)
        val nv = if (lv > 0) Pt(vx / lv, vy / lv) else Pt(-nu.y, nu.x)
        val hw = lu / 2 + d; val hh = lv / 2 + d
        fun p(a: Double, b: Double) = Pt(cx + a * nu.x + b * nv.x, cy + a * nu.y + b * nv.y)
        return RotRect(listOf(p(-hw, -hh), p(hw, -hh), p(hw, hh), p(-hw, hh)), 2 * hw, 2 * hh)
    }

    override fun close() { session.close() }
}
