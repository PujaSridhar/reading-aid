package org.readingaid.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

/**
 * One PARSeq reader exported by export/export_onnx.py: 1x3x32x128 image in [-1, 1] ->
 * 1x26xC probabilities. Greedy decoding stops at the end-of-word mark (index 0); the
 * confidence is the product of the chosen probabilities up to and including that mark,
 * and PARSeq's charset adapter is applied, as in bench/recognisers.py Parseq.read.
 */
class Recognizer(model: ByteArray, private val vocab: List<String>, charsetTest: String, case: String,
                 threads: Int = 2) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession = env.createSession(model, OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(threads)
    })
    private val input = session.inputNames.first()
    private val keep = charsetTest.toSet()
    private val lower = case == "lower"; private val upper = case == "upper"

    data class Result(val text: String, val conf: Double)

    fun read(img: RgbImage): Result {
        val r = resizePilBicubic(img, 128, 32)
        val plane = 32 * 128
        val buf = FloatBuffer.allocate(3 * plane)
        for (i in 0 until plane) {
            val p = r.px[i]
            buf.put(i, (((p shr 16) and 255) / 255f - 0.5f) / 0.5f)
            buf.put(plane + i, (((p shr 8) and 255) / 255f - 0.5f) / 0.5f)
            buf.put(2 * plane + i, ((p and 255) / 255f - 0.5f) / 0.5f)
        }
        val probs: FloatArray
        val steps: Int
        OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, 32, 128)).use { t ->
            session.run(mapOf(input to t)).use { out ->
                val o = out[0] as OnnxTensor
                steps = o.info.shape[1].toInt()
                val fb = o.floatBuffer
                probs = FloatArray(fb.remaining()); fb.get(probs)
            }
        }
        val c = probs.size / steps
        val sb = StringBuilder()
        var conf = 1.0
        for (s in 0 until steps) {
            var best = 0; var bp = probs[s * c]
            for (k in 1 until c) if (probs[s * c + k] > bp) { bp = probs[s * c + k]; best = k }
            conf *= bp
            if (best == 0) break
            sb.append(vocab[best])
        }
        var text = sb.toString()
        if (lower) text = text.lowercase() else if (upper) text = text.uppercase()
        text = text.filter { it in keep }.trim()
        return Result(text, conf)
    }

    override fun close() { session.close() }
}
