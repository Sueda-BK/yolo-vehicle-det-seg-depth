package com.example.vehicle_vision_ai

import com.example.vehicle_vision_ai.core.recording.AvcNal
import com.example.vehicle_vision_ai.core.recording.Mp4Writer
import com.example.vehicle_vision_ai.core.recording.SeekableSink
import com.example.vehicle_vision_ai.core.recording.YuvConverter
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import kotlin.math.abs

class RecordingTest {

    private class MemorySink : SeekableSink {
        val buf = ByteArrayOutputStream()
        var data = ByteArray(0)
        private var pos = 0L
        override fun write(bytes: ByteArray, offset: Int, length: Int) {
            val end = (pos + length).toInt()
            if (end > data.size) data = data.copyOf(end)
            bytes.copyInto(data, pos.toInt(), offset, offset + length)
            pos = end.toLong()
        }
        override fun position() = pos
        override fun seek(position: Long) { pos = position }
        override fun flush() {}
    }

    private fun u32(b: ByteArray, o: Int) = ((b[o].toInt() and 0xFF) shl 24) or ((b[o + 1].toInt() and 0xFF) shl 16) or
        ((b[o + 2].toInt() and 0xFF) shl 8) or (b[o + 3].toInt() and 0xFF)

    private fun topLevelBoxes(b: ByteArray): List<Pair<String, Long>> {
        val out = ArrayList<Pair<String, Long>>()
        var p = 0
        while (p + 8 <= b.size) {
            var size = u32(b, p).toLong() and 0xFFFFFFFFL
            val type = String(b, p + 4, 4, Charsets.US_ASCII)
            if (size == 1L) size = (u32(b, p + 8).toLong() shl 32) or (u32(b, p + 12).toLong() and 0xFFFFFFFFL)
            out.add(type to size)
            if (size <= 0) break
            p += size.toInt()
        }
        return out
    }

    private val sps = byteArrayOf(0x67, 0x42, 0x00, 0x1F, 0x11, 0x22)
    private val pps = byteArrayOf(0x68, 0xCE.toByte(), 0x3C, 0x80.toByte())

    @Test
    fun writesWellFormedMp4WithPatchedMdatAndMoov() {
        val sink = MemorySink()
        val w = Mp4Writer(sink, 720, 1280)
        w.setCodecConfig(byteArrayOf(0, 0, 0, 1) + sps + byteArrayOf(0, 0, 0, 1) + pps)
        w.start()
        for (i in 0 until 10) {
            val nal = byteArrayOf(0, 0, 0, 1, if (i % 5 == 0) 0x65 else 0x41, 1, 2, 3, 4, 5)
            w.writeSample(nal, 0, nal.size, i * 400_000L, keyFrame = i % 5 == 0) // ~2.5 FPS, 3.6 s
        }
        assertTrue(w.finish())
        val boxes = topLevelBoxes(sink.data)
        assertEquals(listOf("ftyp", "mdat", "moov"), boxes.map { it.first })
        assertEquals(sink.data.size.toLong(), boxes.sumOf { it.second })
        // mdat: 16 bayt başlık + 10 × (4 uzunluk + 6 yük)
        assertEquals(16L + 10 * 10, boxes[1].second)
        val s = String(sink.data, Charsets.ISO_8859_1)
        for (t in listOf("mvhd", "tkhd", "mdhd", "hdlr", "avc1", "avcC", "stts", "stss", "stsz", "stco", "elst")) {
            assertTrue("$t kutusu yok", s.contains(t))
        }
        // mvhd süresi (ms): son delta tekrar edilir → 10 × 400 ms = 4000 ms
        val mvhd = s.indexOf("mvhd")
        assertEquals(4000, u32(sink.data, mvhd + 20))
    }

    @Test
    fun emptyRecordingDoesNotFinalize() {
        val sink = MemorySink()
        val w = Mp4Writer(sink, 640, 480)
        w.setCodecConfig(sps, pps)
        w.start()
        assertFalse(w.finish())
    }

    @Test
    fun annexBSplitterHandlesThreeAndFourByteStartCodes() {
        val d = byteArrayOf(0, 0, 0, 1, 0x67, 9, 9, 0, 0, 1, 0x68, 7, 0, 0, 0, 1, 0x65, 1)
        val r = AvcNal.splitAnnexB(d)
        assertEquals(3, r.size)
        assertEquals(listOf(7, 8, 5), r.map { AvcNal.nalType(d, it.first) })
        assertEquals(3, r[0].last - r[0].first + 1)
    }

    @Test
    fun yuvConversionRoundTripsWithinTolerance() {
        val w = 4; val h = 2
        val argb = IntArray(w * h) { 0xFF000000.toInt() or (200 shl 16) or (100 shl 8) or 50 }
        val y = ByteBuffer.allocate(w * h); val u = ByteBuffer.allocate(w * h / 4); val v = ByteBuffer.allocate(w * h / 4)
        YuvConverter.argbToYuv420(argb, w, h, y, w, 1, u, w / 2, 1, v, w / 2, 1)
        val yy = (y.get(0).toInt() and 0xFF) - 16
        val uu = (u.get(0).toInt() and 0xFF) - 128
        val vv = (v.get(0).toInt() and 0xFF) - 128
        val r = (298 * yy + 409 * vv + 128) shr 8
        val g = (298 * yy - 100 * uu - 208 * vv + 128) shr 8
        val b = (298 * yy + 516 * uu + 128) shr 8
        assertTrue(abs(r - 200) <= 3 && abs(g - 100) <= 3 && abs(b - 50) <= 3)
        // NV12: U ve V aynı tamponda, piksel adımı 2
        val uv = ByteBuffer.allocate(w * h / 2)
        YuvConverter.argbToYuv420(argb, w, h, y, w, 1, uv, w, 2, ByteBuffer.wrap(ByteArray(w * h / 2)), w, 2)
        assertEquals(u.get(0), uv.get(0))
    }
}
