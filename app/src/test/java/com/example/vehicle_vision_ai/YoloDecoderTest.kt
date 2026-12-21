package com.example.vehicle_vision_ai

import com.example.vehicle_vision_ai.core.geometry.LetterboxSpec
import com.example.vehicle_vision_ai.core.geometry.MaskContours
import com.example.vehicle_vision_ai.core.model.BuiltInProfiles
import com.example.vehicle_vision_ai.core.model.InputLayout
import com.example.vehicle_vision_ai.core.model.ModelMetadata
import com.example.vehicle_vision_ai.core.model.ResolvedModelSpec
import com.example.vehicle_vision_ai.core.yolo.BoxF
import com.example.vehicle_vision_ai.core.yolo.InstanceMask
import com.example.vehicle_vision_ai.core.yolo.YoloDecoder
import com.example.vehicle_vision_ai.core.yolo.YoloThresholds
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class YoloDecoderTest {

    private val meta = ModelMetadata(null, null, null, false, 3, 1, null, emptyMap())

    private fun segSpec(n: Int, channelsFirst: Boolean = true, e2e: Boolean = false, protoLayout: InputLayout = InputLayout.NCHW) =
        ResolvedModelSpec(
            profile = BuiltInProfiles.CAR_SEGMENTATION_3, assetName = "t", metadata = meta,
            inputLayout = InputLayout.NCHW, inputSize = 640, end2end = e2e,
            predsOutputIndex = 0, predsChannelsFirst = channelsFirst, numCandidates = n,
            numChannels = if (e2e) 38 else 39, maskCoefficients = 32,
            protoOutputIndex = 1, protoLayout = protoLayout, protoHeight = 160, protoWidth = 160
        )

    /** Ham [C,N] tensörü üretir: (cx,cy,w,h normalize, sınıf skorları, 32 katsayı). */
    private fun rawPreds(n: Int, rows: List<FloatArray>, channelsFirst: Boolean = true): FloatArray {
        val c = 39
        val out = FloatArray(c * n)
        rows.forEachIndexed { a, r ->
            for (ch in 0 until c) {
                val v = r.getOrElse(ch) { 0f }
                if (channelsFirst) out[ch * n + a] = v else out[a * c + ch] = v
            }
        }
        return out
    }

    private fun row(cx: Float, cy: Float, w: Float, h: Float, cls: Int, score: Float, coef0: Float = 0f): FloatArray {
        val r = FloatArray(39)
        r[0] = cx / 640f; r[1] = cy / 640f; r[2] = w / 640f; r[3] = h / 640f
        r[4 + cls] = score
        r[7] = coef0
        return r
    }

    @Test
    fun classwiseNmsSuppressesSameClassOnly() {
        val rows = listOf(
            row(200f, 200f, 100f, 100f, 0, 0.9f),
            row(205f, 202f, 100f, 100f, 0, 0.8f),   // aynı sınıf, yüksek IoU → bastırılır
            row(205f, 202f, 100f, 100f, 1, 0.7f),   // farklı sınıf → kalır
            row(500f, 400f, 50f, 50f, 2, 0.30f)     // eşik altı
        )
        val spec = segSpec(4)
        val c = YoloDecoder.decode(spec, rawPreds(4, rows), YoloThresholds())
        assertEquals(2, c.size)
        assertEquals(0, c[0].classId)
        assertEquals(1, c[1].classId)
        assertEquals(150f, c[0].box.x1, 1e-3f)
        assertEquals(250f, c[0].box.x2, 1e-3f)
    }

    @Test
    fun higherThresholdAppliesOnlyToCarClass() {
        val rows = listOf(
            row(200f, 200f, 100f, 100f, 0, 0.60f),  // car 0,60 < 0,70 → atılır
            row(400f, 300f, 60f, 40f, 1, 0.60f),    // wheel 0,60 ≥ 0,45 → kalır
            row(100f, 500f, 80f, 60f, 0, 0.80f)     // car 0,80 → kalır
        )
        val t = YoloThresholds(classConfidence = mapOf(0 to 0.70f))
        val c = YoloDecoder.decode(segSpec(3), rawPreds(3, rows), t)
        assertEquals(listOf(0 to 0.80f, 1 to 0.60f), c.map { it.classId to it.score })
    }

    @Test
    fun transposedLayoutDecodesIdentically() {
        val rows = listOf(row(200f, 200f, 100f, 100f, 0, 0.9f), row(400f, 300f, 60f, 40f, 2, 0.6f))
        val a = YoloDecoder.decode(segSpec(2, true), rawPreds(2, rows, true), YoloThresholds())
        val b = YoloDecoder.decode(segSpec(2, false), rawPreds(2, rows, false), YoloThresholds())
        assertEquals(a.map { it.box to it.classId }, b.map { it.box to it.classId })
    }

    @Test
    fun end2endOutputIsReadAsXyxyScoreClassWithoutSecondNms() {
        val n = 3
        val c = 38
        val p = FloatArray(n * c)
        fun put(a: Int, vals: FloatArray) { for (i in vals.indices) p[a * c + i] = vals[i] }
        put(0, floatArrayOf(100f / 640, 100f / 640, 200f / 640, 200f / 640, 0.9f, 0f))
        put(1, floatArrayOf(102f / 640, 101f / 640, 201f / 640, 199f / 640, 0.85f, 0f)) // örtüşen, yine de kalır
        put(2, floatArrayOf(0f, 0f, 0.1f, 0.1f, 0.2f, 1f))
        val out = YoloDecoder.decode(segSpec(n, channelsFirst = false, e2e = true), p, YoloThresholds())
        assertEquals(2, out.size)
        assertEquals(100f, out[0].box.x1, 1e-3f)
    }

    @Test
    fun maskIsBuiltFromProtoTimesCoefficientsAndCroppedToBoxAndContent() {
        val spec = segSpec(1)
        val lb = LetterboxSpec.compute(640, 480) // içerik y∈[80,560)
        val proto = FloatArray(32 * 160 * 160)
        // Prototip 0: sol yarı +6, sağ yarı -6
        for (y in 0 until 160) for (x in 0 until 160) proto[y * 160 + x] = if (x < 80) 6f else -6f
        val coefs = FloatArray(32).also { it[0] = 1f }
        val box = BoxF(200f, 40f, 440f, 300f) // üst kısmı dolguda
        val m = YoloDecoder.buildMask(spec, proto, coefs, box, lb)
        val thr = InstanceMask.thresholdByte(0.5f)
        assertEquals(80, m.top) // dolgu kırpıldı
        assertTrue(m.isOn(250, 200, thr))
        assertTrue(!m.isOn(400, 200, thr))
        assertTrue(!m.isOn(100, 200, thr)) // kutu dışı
        // Sınır yaklaşık x=320 civarında
        assertTrue(m.isOn(318, 200, thr))
        assertTrue(!m.isOn(323, 200, thr))
    }

    @Test
    fun nhwcProtoGivesSameMaskAsNchw() {
        val lb = LetterboxSpec.compute(640, 640)
        val nchw = FloatArray(32 * 160 * 160)
        val nhwc = FloatArray(32 * 160 * 160)
        val rnd = java.util.Random(7)
        for (k in 0 until 32) for (y in 0 until 160) for (x in 0 until 160) {
            val v = rnd.nextGaussian().toFloat()
            nchw[k * 25600 + y * 160 + x] = v
            nhwc[(y * 160 + x) * 32 + k] = v
        }
        val coefs = FloatArray(32) { rnd.nextGaussian().toFloat() }
        val box = BoxF(33.3f, 50.7f, 401.2f, 333.9f)
        val a = YoloDecoder.buildMask(segSpec(1), nchw, coefs, box, lb)
        val b = YoloDecoder.buildMask(segSpec(1, protoLayout = InputLayout.NHWC), nhwc, coefs, box, lb)
        assertTrue(a.prob.contentEquals(b.prob))
    }

    @Test
    fun contoursFollowRealSilhouetteIncludingHoles() {
        val square = InstanceMask.fromBinary(10, 10, 20, 20) { _, _ -> true }
        val polys = MaskContours.trace(square, 128, simplifyEpsilon = 0f)
        assertEquals(1, polys.size)
        assertEquals(4, polys[0].size / 2)
        val ring = InstanceMask.fromBinary(0, 0, 30, 30) { x, y -> !(x in 10..19 && y in 10..19) }
        assertEquals(2, MaskContours.trace(ring, 128).size)
        val lShape = InstanceMask.fromBinary(0, 0, 20, 20) { x, y -> x < 5 || y >= 15 }
        assertEquals(6, MaskContours.trace(lShape, 128, simplifyEpsilon = 0f)[0].size / 2)
    }
}
