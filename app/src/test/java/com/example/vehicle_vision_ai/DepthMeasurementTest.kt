package com.example.vehicle_vision_ai

import com.example.vehicle_vision_ai.core.depth.DepthGrid
import com.example.vehicle_vision_ai.core.depth.DepthMeasurement
import com.example.vehicle_vision_ai.core.depth.DepthScale
import com.example.vehicle_vision_ai.core.depth.DistanceText
import com.example.vehicle_vision_ai.core.depth.MaskedObject
import com.example.vehicle_vision_ai.core.depth.MeasurementConfig
import com.example.vehicle_vision_ai.core.depth.VehicleDistance
import com.example.vehicle_vision_ai.core.depth.VehicleSelection
import com.example.vehicle_vision_ai.core.geometry.LetterboxSpec
import com.example.vehicle_vision_ai.core.yolo.BoxF
import com.example.vehicle_vision_ai.core.yolo.InstanceMask
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DepthMeasurementTest {

    // 640×480 kaynak → 640×480 içerik, üst/alt 80 px dolgu
    private val lb = LetterboxSpec.compute(640, 480)
    private val cfg = MeasurementConfig()

    private fun grid(fill: Float = 9f) = FloatArray(640 * 640) { fill }

    private fun rectMask(x0: Int, y0: Int, x1: Int, y1: Int, holeTest: (Int, Int) -> Boolean = { _, _ -> false }) =
        InstanceMask.fromBinary(x0, y0, x1 - x0, y1 - y0) { x, y -> !holeTest(x, y) }

    /**
     * Kabul senaryosu (sağlam ölçüm): aynı araçta dokunulan değer 6,20 m, tampon bölgesinde
     * 2,34 m; maske alt kenardan 3 px zemine taşıyor (0,40 m) ve kutu içi zemin 0,40 m; ikinci
     * araç 1,10 m. İlk araç 2,34 m ve tampon bölgesinde bir nokta, ikinci araç 1,10 m vermeli.
     */
    @Test
    fun acceptanceScenarioIgnoresMaskBleedAndReturnsBumperRegion() {
        val v = grid()
        // Araç 1: kutu 100..300 × 200..400; gerçek gövde y<380, maske 3 px zemine taşıyor
        val car1Mask = rectMask(100, 200, 300, 400) { _, y -> y >= 383 }
        for (y in 200 until 380) for (x in 100 until 300) v[y * 640 + x] = 6.2f
        for (y in 246..254) for (x in 146..154) v[y * 640 + x] = 2.34f // tampon bölgesi
        for (y in 380 until 400) for (x in 100 until 300) v[y * 640 + x] = 0.40f // zemin (taşma dahil)
        // Araç 2: 400..500 × 200..300 = 1,10 m
        val car2Mask = rectMask(400, 200, 500, 300)
        for (y in 200 until 300) for (x in 400 until 500) v[y * 640 + x] = 1.10f

        val depth = DepthGrid(640, 640, v, lb)
        val cars = listOf(
            MaskedObject(1, 0, 0.9f, BoxF(100f, 200f, 300f, 400f), car1Mask),
            MaskedObject(2, 0, 0.8f, BoxF(400f, 200f, 500f, 300f), car2Mask)
        )
        assertEquals(1, VehicleSelection.selectAt(260, 300, cars, emptyList(), 0.5f)) // dokunulan 6,20 m
        val m1 = DepthMeasurement.nearestVisiblePoint(depth, car1Mask, lb, cfg) as VehicleDistance.Measured
        assertEquals(2.34f, m1.meters, 1e-6f)
        assertTrue("x=${m1.gridX}", m1.gridX in 146..154)
        assertTrue("y=${m1.gridY}", m1.gridY in 246..254)
        assertEquals(m1.gridX + 0.5f, m1.source.x, 1e-3f)
        assertEquals(m1.gridY + 0.5f - 80f, m1.source.y, 1e-3f)
        assertFalse(m1.lowConfidence)
        assertEquals("Araca uzaklık ≈ 2,34 m", DistanceText.distanceTitle(m1.meters))

        assertEquals(2, VehicleSelection.selectAt(450, 250, cars, emptyList(), 0.5f))
        val m2 = DepthMeasurement.nearestVisiblePoint(depth, car2Mask, lb, cfg) as VehicleDistance.Measured
        assertEquals(1.10f, m2.meters, 1e-6f)
        assertEquals("Araca uzaklık ≈ 1,10 m", DistanceText.distanceTitle(m2.meters))
    }

    @Test
    fun invalidValuesAreIgnored() {
        val v = grid(5f)
        val mask = rectMask(100, 100, 140, 140)
        v[120 * 640 + 120] = Float.NaN
        v[120 * 640 + 121] = Float.POSITIVE_INFINITY
        v[120 * 640 + 122] = 0f
        v[120 * 640 + 123] = -1f
        v[120 * 640 + 124] = Float.NEGATIVE_INFINITY
        val r = DepthMeasurement.nearestVisiblePoint(DepthGrid(640, 640, v, lb), mask, lb) as VehicleDistance.Measured
        assertEquals(5f, r.meters, 0f)
    }

    @Test
    fun emptyMaskOrAllInvalidReportsNoValidSamples() {
        val v = grid(Float.NaN)
        assertEquals(VehicleDistance.NoValidSamples,
            DepthMeasurement.nearestVisiblePoint(DepthGrid(640, 640, v, lb), rectMask(100, 100, 120, 120), lb))
        assertEquals(VehicleDistance.NoValidSamples,
            DepthMeasurement.nearestVisiblePoint(DepthGrid(640, 640, grid(), lb), InstanceMask.empty(), lb))
    }

    @Test
    fun singlePixelOutlierDoesNotBecomeTheNearestPoint() {
        val v = grid(8f)
        val mask = rectMask(200, 200, 260, 260)
        v[230 * 640 + 230] = 1.0f
        val r = DepthMeasurement.nearestVisiblePoint(DepthGrid(640, 640, v, lb), mask, lb) as VehicleDistance.Measured
        assertEquals(8f, r.meters, 0f)
        assertTrue(DistanceText.subtitle(1f, lowConfidence = true).contains("Tekil tahmin • güven düşük"))
    }

    @Test
    fun equalMinimumRegionsPickRowMajorFirstDeterministically() {
        val v = grid(8f)
        val mask = rectMask(200, 200, 300, 300)
        for (y in 260..266) for (x in 210..216) v[y * 640 + x] = 3f
        for (y in 220..226) for (x in 270..276) v[y * 640 + x] = 3f
        val r = DepthMeasurement.nearestVisiblePoint(DepthGrid(640, 640, v, lb), mask, lb) as VehicleDistance.Measured
        assertEquals(3f, r.meters, 0f)
        assertTrue(r.gridY in 220..226 && r.gridX in 270..276)
        val again = DepthMeasurement.nearestVisiblePoint(DepthGrid(640, 640, v, lb), mask, lb) as VehicleDistance.Measured
        assertEquals(r.gridX, again.gridX)
        assertEquals(r.gridY, again.gridY)
    }

    @Test
    fun erosionRemovesBorderAndShrinksForSmallMasks() {
        val m = BooleanArray(20 * 20) { true }
        val e = DepthMeasurement.erode(m, 20, 20, 4)
        assertEquals(12 * 12, e.count { it })
        assertFalse(e[0]); assertTrue(e[10 * 20 + 10])
    }

    @Test
    fun overlappingCarsSelectHigherProbabilityThenConfidenceThenId() {
        fun probMask(p: Int) = InstanceMask(100, 100, 50, 50, ByteArray(2500) { p.toByte() })
        val a = MaskedObject(5, 0, 0.6f, BoxF(100f, 100f, 150f, 150f), probMask(200))
        val b = MaskedObject(3, 0, 0.9f, BoxF(100f, 100f, 150f, 150f), probMask(230))
        assertEquals(3, VehicleSelection.selectAt(120, 120, listOf(a, b), emptyList(), 0.5f))
        val c = MaskedObject(7, 0, 0.95f, BoxF(100f, 100f, 150f, 150f), probMask(230))
        assertEquals(7, VehicleSelection.selectAt(120, 120, listOf(a, b, c), emptyList(), 0.5f))
        val d = MaskedObject(2, 0, 0.95f, BoxF(100f, 100f, 150f, 150f), probMask(230))
        assertEquals(2, VehicleSelection.selectAt(120, 120, listOf(a, b, c, d), emptyList(), 0.5f))
    }

    @Test
    fun beyondTwentyMetersKeepsRealEstimate() {
        val v = grid(30f)
        val mask = rectMask(300, 300, 310, 310)
        for (y in 300 until 310) for (x in 300 until 310) v[y * 640 + x] = 24.6f
        val r = DepthMeasurement.nearestVisiblePoint(DepthGrid(640, 640, v, lb), mask, lb) as VehicleDistance.Measured
        assertEquals(24.6f, r.meters, 1e-5f)
        assertEquals("Araca uzaklık ≈ 24,60 m", DistanceText.distanceTitle(r.meters))
        assertTrue(DistanceText.subtitle(r.meters, false).contains("20 m üzeri"))
        assertEquals(DepthScale.colorFor(20f), DepthScale.colorFor(24.6f))
    }

    @Test
    fun paddingIsExcludedFromMeasurement() {
        val v = grid(6f)
        // Maske dolguya taşıyor (y 60..120, içerik 80'den başlar); dolguda 0,1 m var
        val mask = rectMask(200, 60, 240, 120)
        for (y in 60 until 80) for (x in 200 until 240) v[y * 640 + x] = 0.1f
        val r = DepthMeasurement.nearestVisiblePoint(DepthGrid(640, 640, v, lb), mask, lb) as VehicleDistance.Measured
        assertEquals(6f, r.meters, 0f)
        assertTrue(r.gridY >= 80)
    }

    @Test
    fun backgroundTapClearsAndPartTapRoutesOnlyWhenUnambiguous() {
        val car = MaskedObject(1, 0, 0.9f, BoxF(100f, 100f, 300f, 300f), rectMask(100, 100, 300, 300) { x, y -> x in 180..220 && y in 180..220 })
        val wheel = MaskedObject(10, 1, 0.9f, BoxF(185f, 185f, 215f, 215f), rectMask(185, 185, 215, 215))
        assertNull(VehicleSelection.selectAt(20, 20, listOf(car), listOf(wheel), 0.5f))
        // Car maskesindeki boşluğa denk gelen tekerlek → araca yönlenir
        assertEquals(1, VehicleSelection.selectAt(200, 200, listOf(car), listOf(wheel), 0.5f))
        // İki araca da uyan parça → belirsiz, seçim yok
        val car2 = MaskedObject(2, 0, 0.9f, BoxF(150f, 150f, 260f, 260f), rectMask(150, 150, 260, 260) { x, y -> x in 180..220 && y in 180..220 })
        assertNull(VehicleSelection.selectAt(200, 200, listOf(car, car2), listOf(wheel), 0.5f))
    }

    @Test
    fun differentMaskPlaneUsesNearestNeighbourMapping() {
        val v = grid(7f)
        val segPlane = LetterboxSpec.compute(640, 480, 320) // farklı düzlem (yarı çözünürlük)
        val mask = InstanceMask.fromBinary(50, 70, 20, 20) { _, _ -> true } // 320 düzleminde
        // 320 düzlemindeki (50..70, 70..90) → kaynak (100..140, 60..100) → 640 düzlemi (100..140, 140..180)
        for (y in 140 until 180) for (x in 100 until 140) v[y * 640 + x] = 2.5f
        v[50 * 640 + 50] = 0.5f // maske dışı
        val r = DepthMeasurement.nearestVisiblePoint(DepthGrid(640, 640, v, lb), mask, segPlane) as VehicleDistance.Measured
        assertEquals(2.5f, r.meters, 0f)
    }

    @Test
    fun distanceTextUsesTurkishCommaAndAvoidsMisleadingZero() {
        assertEquals("2,34 m", DistanceText.meters(2.34f))
        assertEquals("< 0,01 m", DistanceText.meters(0.004f))
        assertEquals("0,01 m", DistanceText.meters(0.01f))
        assertEquals(DepthScale.INVALID_ARGB, DepthScale.colorFor(Float.NaN))
        assertEquals(DepthScale.colorFor(0.5f), DepthScale.colorFor(0.0001f))
    }

    @Test
    fun colorScaleGoesFromRedNearToBlueFar() {
        val range = com.example.vehicle_vision_ai.core.depth.DepthRange(1f, 4f, adaptive = true)
        fun rgb(c: Int) = Triple((c shr 16) and 255, (c shr 8) and 255, c and 255)
        val (rn, _, bn) = rgb(DepthScale.colorFor(1f, range))
        val (rf, _, bf) = rgb(DepthScale.colorFor(4f, range))
        assertTrue("yakın kırmızı olmalı: r=$rn b=$bn", rn > 150 && bn < 80)
        assertTrue("uzak mavi olmalı: r=$rf b=$bf", bf > 120 && rf < 100)
        // Aralık içinde renk değişmeli (hassas): 1,5 m ile 2 m farklı
        assertTrue(DepthScale.colorFor(1.5f, range) != DepthScale.colorFor(2f, range))
        assertEquals(1f, DepthScale.metersAt(0f, range), 1e-4f)
        assertEquals(4f, DepthScale.metersAt(1f, range), 1e-4f)
    }

    @Test
    fun robustRangeIgnoresPaddingInvalidAndOutliers() {
        val v = FloatArray(640 * 640) { Float.NaN }
        val rnd = java.util.Random(3)
        for (y in 80 until 560) for (x in 0 until 640) v[y * 640 + x] = 1f + 2f * rnd.nextFloat() // 1–3 m
        v[300 * 640 + 300] = 500f; v[300 * 640 + 304] = 0.001f
        val r = DepthScale.robustRange(v, 640, 0, 80, 640, 560)!!
        assertTrue(r.near in 1f..1.2f && r.far in 2.8f..3f)
        assertTrue(r.adaptive)
        val policy = com.example.vehicle_vision_ai.core.depth.DepthRangePolicy().apply { smoothing = true }
        val a = policy.next(r)
        val b = policy.next(com.example.vehicle_vision_ai.core.depth.DepthRange(5f, 10f, true))
        assertTrue("yumuşatma ani sıçramayı azaltmalı", b.near < 5f && b.near > a.near)
        policy.adaptive = false
        assertEquals(DepthScale.FIXED_RANGE, policy.next(r))
    }
}
