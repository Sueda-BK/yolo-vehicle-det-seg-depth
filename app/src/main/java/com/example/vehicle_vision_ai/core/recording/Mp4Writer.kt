package com.example.vehicle_vision_ai.core.recording

import java.io.ByteArrayOutputStream
import java.io.DataOutputStream

/** Konumlanabilir çıkış: seçilen hedef dosyaya doğrudan yazılır (ara kopya yok). */
interface SeekableSink {
    fun write(bytes: ByteArray, offset: Int, length: Int)
    fun position(): Long
    fun seek(position: Long)
    fun flush()
}

/** H.264 Annex-B yardımcıları. */
object AvcNal {
    /** Başlangıç kodları (00 00 01 / 00 00 00 01) arasındaki NAL birimlerinin [başlangıç, bitiş) aralıkları. */
    fun splitAnnexB(data: ByteArray, offset: Int = 0, length: Int = data.size - offset): List<IntRange> {
        val end = offset + length
        val starts = ArrayList<Int>() // yük başlangıçları
        val codeStarts = ArrayList<Int>()
        var i = offset
        while (i + 2 < end) {
            if (data[i].toInt() == 0 && data[i + 1].toInt() == 0) {
                if (data[i + 2].toInt() == 1) {
                    codeStarts.add(if (i > offset && data[i - 1].toInt() == 0) i - 1 else i)
                    starts.add(i + 3); i += 3; continue
                }
            }
            i++
        }
        if (starts.isEmpty()) return emptyList()
        val out = ArrayList<IntRange>()
        for (k in starts.indices) {
            val s = starts[k]
            val e = if (k + 1 < starts.size) codeStarts[k + 1] else end
            if (e > s) out.add(s until e)
        }
        return out
    }

    fun nalType(data: ByteArray, payloadStart: Int): Int = data[payloadStart].toInt() and 0x1F

    fun startsWithStartCode(data: ByteArray, offset: Int, length: Int): Boolean =
        length >= 4 && data[offset].toInt() == 0 && data[offset + 1].toInt() == 0 &&
            (data[offset + 2].toInt() == 1 || (data[offset + 2].toInt() == 0 && data[offset + 3].toInt() == 1))
}

/** İlk kareye göre monotonik sunum zamanı (µs). Analiz FPS'i düşse de gerçek süre korunur. */
class PtsNormalizer(private val minStepUs: Long = 1_000L) {
    private var firstNanos = Long.MIN_VALUE
    private var lastUs = Long.MIN_VALUE

    fun next(captureNanos: Long): Long {
        if (firstNanos == Long.MIN_VALUE) firstNanos = captureNanos
        var us = (captureNanos - firstNanos) / 1_000L
        if (lastUs != Long.MIN_VALUE && us < lastUs + minStepUs) us = lastUs + minStepUs
        lastUs = us
        return us
    }

    val lastPtsUs: Long get() = if (lastUs == Long.MIN_VALUE) 0 else lastUs
}

/**
 * Tek video izli, sessiz MP4 (ISO BMFF) yazıcı. MediaMuxer'ın FileDescriptor kurucusu API 26
 * gerektirdiğinden, API 24–25 dahil tüm sürümlerde Storage Access Framework hedefine doğrudan
 * yazabilmek için kullanılır. mdat önce akıtılır, moov sona yazılır ve mdat boyutu geri
 * yamalanır (64-bit largesize). Kare verisi RAM'de biriktirilmez; yalnızca örnek tablosu (kare
 * başına boyut, zaman, ofset) tutulur.
 */
class Mp4Writer(private val sink: SeekableSink, private val width: Int, private val height: Int) {

    private var sps: ByteArray? = null
    private var pps: ByteArray? = null
    private var mdatStart = -1L
    private var finished = false

    private var count = 0
    private var sizes = IntArray(256)
    private var pts = LongArray(256)
    private var offsets = LongArray(256)
    private var keyFlags = BooleanArray(256)

    val sampleCount: Int get() = count

    /** Kodlayıcı yapılandırması (SPS/PPS), başlangıç kodlu ya da ham NAL. */
    fun setCodecConfig(spsOrConfig: ByteArray, ppsBytes: ByteArray? = null) {
        if (ppsBytes != null) {
            sps = stripStartCode(spsOrConfig); pps = stripStartCode(ppsBytes)
        } else {
            for (r in AvcNal.splitAnnexB(spsOrConfig)) {
                when (AvcNal.nalType(spsOrConfig, r.first)) {
                    7 -> sps = spsOrConfig.copyOfRange(r.first, r.last + 1)
                    8 -> pps = spsOrConfig.copyOfRange(r.first, r.last + 1)
                }
            }
        }
    }

    val hasCodecConfig: Boolean get() = sps != null && pps != null

    fun start() {
        check(mdatStart < 0) { "Yazıcı zaten başlatıldı" }
        val ftyp = box("ftyp") {
            it.writeBytes("isom"); it.writeInt(512)
            it.writeBytes("isom"); it.writeBytes("iso2"); it.writeBytes("avc1"); it.writeBytes("mp41")
        }
        sink.write(ftyp, 0, ftyp.size)
        mdatStart = sink.position()
        val hdr = ByteArray(16)
        writeInt(hdr, 0, 1)            // size=1 → largesize izler
        "mdat".toByteArray(Charsets.US_ASCII).copyInto(hdr, 4)
        sink.write(hdr, 0, 16)
    }

    /** Kodlanmış bir erişim birimi yazar (Annex-B veya 4 bayt uzunluk önekli). */
    fun writeSample(data: ByteArray, offset: Int, length: Int, ptsUs: Long, keyFrame: Boolean) {
        check(mdatStart >= 0 && !finished) { "Yazıcı başlatılmadı veya kapandı" }
        val start = sink.position()
        var written = 0
        if (AvcNal.startsWithStartCode(data, offset, length)) {
            val lenBuf = ByteArray(4)
            for (r in AvcNal.splitAnnexB(data, offset, length)) {
                val type = AvcNal.nalType(data, r.first)
                if (type == 7) { if (sps == null) sps = data.copyOfRange(r.first, r.last + 1); continue }
                if (type == 8) { if (pps == null) pps = data.copyOfRange(r.first, r.last + 1); continue }
                if (type == 9) continue // erişim birimi ayırıcı
                val n = r.last - r.first + 1
                writeInt(lenBuf, 0, n)
                sink.write(lenBuf, 0, 4)
                sink.write(data, r.first, n)
                written += 4 + n
            }
        } else {
            sink.write(data, offset, length)
            written = length
        }
        if (written == 0) return
        ensureCapacity(count + 1)
        sizes[count] = written
        pts[count] = ptsUs
        offsets[count] = start
        keyFlags[count] = keyFrame
        count++
    }

    /**
     * moov'u yazar ve mdat boyutunu yamalar. Örnek yoksa veya yapılandırma eksikse false döner
     * (çağıran yarım dosyayı siler).
     */
    fun finish(): Boolean {
        if (finished) return count > 0
        finished = true
        if (mdatStart < 0 || count == 0 || sps == null || pps == null) return false
        val end = sink.position()
        val moov = buildMoov()
        sink.write(moov, 0, moov.size)
        val after = sink.position()
        sink.seek(mdatStart + 8)
        val ls = ByteArray(8)
        writeLong(ls, 0, end - mdatStart)
        sink.write(ls, 0, 8)
        sink.seek(after)
        sink.flush()
        return true
    }

    // ------------------------------------------------------------------

    private fun buildMoov(): ByteArray {
        val timescale = 90_000
        val n = count
        val ticks = LongArray(n) { pts[it] * 9 / 100 }
        val sorted = ticks.copyOf().also { it.sort() }
        var delay = 0L
        for (i in 0 until n) delay = maxOf(delay, sorted[i] - ticks[i])
        val dts = sorted
        val deltas = LongArray(n) { i -> if (i + 1 < n) dts[i + 1] - dts[i] else 0L }
        val lastDelta = if (n >= 2) maxOf(1L, deltas[n - 2]) else 3000L
        deltas[n - 1] = lastDelta
        val mediaDuration = deltas.sum()
        val movieDuration = mediaDuration * 1000 / timescale
        val ctts = LongArray(n) { ticks[it] - dts[it] + delay }
        val needCtts = ctts.any { it != 0L }
        val maxOffset = offsets[n - 1] + sizes[n - 1]
        val use64 = maxOffset > 0xFFFFFFFFL

        return box("moov") { moov ->
            moov.write(fullBox("mvhd", 0, 0) {
                it.writeInt(0); it.writeInt(0); it.writeInt(1000); it.writeInt(movieDuration.toInt())
                it.writeInt(0x00010000); it.writeShort(0x0100); it.writeShort(0)
                it.writeInt(0); it.writeInt(0)
                writeMatrix(it)
                repeat(6) { _ -> it.writeInt(0) }
                it.writeInt(2)
            })
            moov.write(box("trak") { trak ->
                trak.write(fullBox("tkhd", 0, 3) {
                    it.writeInt(0); it.writeInt(0); it.writeInt(1); it.writeInt(0)
                    it.writeInt(movieDuration.toInt())
                    it.writeInt(0); it.writeInt(0)
                    it.writeShort(0); it.writeShort(0); it.writeShort(0); it.writeShort(0)
                    writeMatrix(it)
                    it.writeInt(width shl 16); it.writeInt(height shl 16)
                })
                trak.write(box("edts") { edts ->
                    edts.write(fullBox("elst", 0, 0) {
                        it.writeInt(1); it.writeInt(movieDuration.toInt()); it.writeInt(delay.toInt())
                        it.writeShort(1); it.writeShort(0)
                    })
                })
                trak.write(box("mdia") { mdia ->
                    mdia.write(fullBox("mdhd", 0, 0) {
                        it.writeInt(0); it.writeInt(0); it.writeInt(timescale); it.writeInt(mediaDuration.toInt())
                        it.writeShort(0x55C4) // 'und'
                        it.writeShort(0)
                    })
                    mdia.write(fullBox("hdlr", 0, 0) {
                        it.writeInt(0); it.writeBytes("vide"); it.writeInt(0); it.writeInt(0); it.writeInt(0)
                        it.writeBytes("VideoHandler"); it.writeByte(0)
                    })
                    mdia.write(box("minf") { minf ->
                        minf.write(fullBox("vmhd", 0, 1) { it.writeShort(0); it.writeShort(0); it.writeShort(0); it.writeShort(0) })
                        minf.write(box("dinf") { dinf ->
                            dinf.write(fullBox("dref", 0, 0) { it.writeInt(1); it.write(fullBox("url ", 0, 1) {}) })
                        })
                        minf.write(box("stbl") { stbl ->
                            stbl.write(fullBox("stsd", 0, 0) { it.writeInt(1); it.write(avc1()) })
                            stbl.write(fullBox("stts", 0, 0) {
                                val runs = runLength(deltas)
                                it.writeInt(runs.size)
                                for ((c, d) in runs) { it.writeInt(c); it.writeInt(d.toInt()) }
                            })
                            if (needCtts) stbl.write(fullBox("ctts", 0, 0) {
                                val runs = runLength(ctts)
                                it.writeInt(runs.size)
                                for ((c, d) in runs) { it.writeInt(c); it.writeInt(d.toInt()) }
                            })
                            val keys = (0 until n).filter { keyFlags[it] }
                            if (keys.size < n) stbl.write(fullBox("stss", 0, 0) {
                                it.writeInt(keys.size); for (k in keys) it.writeInt(k + 1)
                            })
                            stbl.write(fullBox("stsc", 0, 0) { it.writeInt(1); it.writeInt(1); it.writeInt(1); it.writeInt(1) })
                            stbl.write(fullBox("stsz", 0, 0) {
                                it.writeInt(0); it.writeInt(n); for (i in 0 until n) it.writeInt(sizes[i])
                            })
                            if (use64) stbl.write(fullBox("co64", 0, 0) {
                                it.writeInt(n); for (i in 0 until n) it.writeLong(offsets[i])
                            }) else stbl.write(fullBox("stco", 0, 0) {
                                it.writeInt(n); for (i in 0 until n) it.writeInt(offsets[i].toInt())
                            })
                        })
                    })
                })
            })
        }
    }

    private fun avc1(): ByteArray = box("avc1") {
        repeat(6) { _ -> it.writeByte(0) }
        it.writeShort(1)
        it.writeShort(0); it.writeShort(0); repeat(3) { _ -> it.writeInt(0) }
        it.writeShort(width); it.writeShort(height)
        it.writeInt(0x00480000); it.writeInt(0x00480000)
        it.writeInt(0); it.writeShort(1)
        val name = ByteArray(32)
        it.write(name)
        it.writeShort(0x0018); it.writeShort(-1)
        it.write(box("avcC") { c ->
            val s = sps!!
            val p = pps!!
            c.writeByte(1)
            c.writeByte(s.getOrElse(1) { 66 }.toInt())
            c.writeByte(s.getOrElse(2) { 0 }.toInt())
            c.writeByte(s.getOrElse(3) { 30 }.toInt())
            c.writeByte(0xFF)          // lengthSizeMinusOne = 3
            c.writeByte(0xE1)          // 1 SPS
            c.writeShort(s.size); c.write(s)
            c.writeByte(1)
            c.writeShort(p.size); c.write(p)
        })
    }

    private fun runLength(v: LongArray): List<Pair<Int, Long>> {
        val out = ArrayList<Pair<Int, Long>>()
        var i = 0
        while (i < v.size) {
            var j = i
            while (j + 1 < v.size && v[j + 1] == v[i]) j++
            out.add((j - i + 1) to v[i])
            i = j + 1
        }
        return out
    }

    private fun ensureCapacity(n: Int) {
        if (n <= sizes.size) return
        val cap = maxOf(n, sizes.size * 2)
        sizes = sizes.copyOf(cap); pts = pts.copyOf(cap); offsets = offsets.copyOf(cap); keyFlags = keyFlags.copyOf(cap)
    }

    private fun stripStartCode(b: ByteArray): ByteArray {
        val r = AvcNal.splitAnnexB(b)
        return if (r.isEmpty()) b else b.copyOfRange(r[0].first, r[0].last + 1)
    }

    private fun writeMatrix(o: DataOutputStream) {
        val m = intArrayOf(0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000)
        for (v in m) o.writeInt(v)
    }

    private fun box(type: String, body: (DataOutputStream) -> Unit): ByteArray {
        val bos = ByteArrayOutputStream()
        val out = DataOutputStream(bos)
        body(out)
        out.flush()
        val payload = bos.toByteArray()
        val res = ByteArray(8 + payload.size)
        writeInt(res, 0, res.size)
        type.toByteArray(Charsets.US_ASCII).copyInto(res, 4)
        payload.copyInto(res, 8)
        return res
    }

    private fun fullBox(type: String, version: Int, flags: Int, body: (DataOutputStream) -> Unit): ByteArray = box(type) {
        it.writeInt((version shl 24) or (flags and 0xFFFFFF))
        body(it)
    }

    private fun writeInt(b: ByteArray, o: Int, v: Int) {
        b[o] = (v ushr 24).toByte(); b[o + 1] = (v ushr 16).toByte(); b[o + 2] = (v ushr 8).toByte(); b[o + 3] = v.toByte()
    }

    private fun writeLong(b: ByteArray, o: Int, v: Long) {
        writeInt(b, o, (v ushr 32).toInt()); writeInt(b, o + 4, v.toInt())
    }
}
