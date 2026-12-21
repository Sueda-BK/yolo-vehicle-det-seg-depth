package com.example.vehicle_vision_ai.core.model

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.Inflater

/**
 * Ultralytics, TFLite export'unun sonuna metadata.json içeren bir ZIP ekler. Bu okuyucu,
 * belleğe eşlenmiş (mmap) model tamponunun yalnızca sonundaki ZIP dizinini okur; modelin
 * tamamını kopyalamaz. Gömülü metadata yoksa null döner.
 */
object TfliteMetadata {

    private const val EOCD_SIG = 0x06054b50
    private const val CEN_SIG = 0x02014b50
    private const val LOC_SIG = 0x04034b50
    private const val MAX_METADATA_BYTES = 1 shl 20

    fun readEmbeddedJson(model: ByteBuffer, entryName: String = "metadata.json"): String? {
        val buf = model.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        val size = buf.limit()
        if (size < 22) return null

        val eocd = findEocd(buf, size) ?: return null
        val entries = buf.getShort(eocd + 10).toInt() and 0xFFFF
        val cdSize = buf.getInt(eocd + 12).toLong() and 0xFFFFFFFFL
        val cdOffset = buf.getInt(eocd + 16).toLong() and 0xFFFFFFFFL
        val cdStart = eocd - cdSize
        if (cdStart < 0) return null
        // ZIP, düz bir dosyanın sonuna eklendiyse kayıtlı ofsetler ZIP başlangıcına göre olabilir.
        val shift = cdStart - cdOffset

        var p = cdStart
        repeat(entries) {
            if (p + 46 > size || buf.getInt(p.toInt()) != CEN_SIG) return null
            val pi = p.toInt()
            val method = buf.getShort(pi + 10).toInt() and 0xFFFF
            val compSize = buf.getInt(pi + 20).toLong() and 0xFFFFFFFFL
            val uncompSize = buf.getInt(pi + 24).toLong() and 0xFFFFFFFFL
            val nameLen = buf.getShort(pi + 28).toInt() and 0xFFFF
            val extraLen = buf.getShort(pi + 30).toInt() and 0xFFFF
            val commentLen = buf.getShort(pi + 32).toInt() and 0xFFFF
            val localOffset = buf.getInt(pi + 42).toLong() and 0xFFFFFFFFL
            val name = readAscii(buf, pi + 46, nameLen)
            if (name == entryName) {
                if (compSize > MAX_METADATA_BYTES || uncompSize > MAX_METADATA_BYTES) return null
                val local = when {
                    isLocalHeader(buf, localOffset, size) -> localOffset
                    isLocalHeader(buf, localOffset + shift, size) -> localOffset + shift
                    else -> return null
                }.toInt()
                val lNameLen = buf.getShort(local + 26).toInt() and 0xFFFF
                val lExtraLen = buf.getShort(local + 28).toInt() and 0xFFFF
                val dataStart = local + 30 + lNameLen + lExtraLen
                if (dataStart + compSize > size) return null
                val comp = ByteArray(compSize.toInt())
                for (i in comp.indices) comp[i] = buf.get(dataStart + i)
                val bytes = when (method) {
                    0 -> comp
                    8 -> inflate(comp, uncompSize.toInt()) ?: return null
                    else -> return null
                }
                return String(bytes, Charsets.UTF_8)
            }
            p += 46L + nameLen + extraLen + commentLen
        }
        return null
    }

    fun readMetadata(model: ByteBuffer): ModelMetadata? =
        readEmbeddedJson(model)?.let { runCatching { ModelMetadata.fromJson(it) }.getOrNull() }

    private fun findEocd(buf: ByteBuffer, size: Int): Int? {
        val minPos = maxOf(0, size - 22 - 0xFFFF)
        var i = size - 22
        while (i >= minPos) {
            if (buf.getInt(i) == EOCD_SIG) return i
            i--
        }
        return null
    }

    private fun isLocalHeader(buf: ByteBuffer, offset: Long, size: Int): Boolean =
        offset >= 0 && offset + 30 <= size && buf.getInt(offset.toInt()) == LOC_SIG

    private fun readAscii(buf: ByteBuffer, start: Int, len: Int): String {
        val b = ByteArray(len)
        for (i in 0 until len) b[i] = buf.get(start + i)
        return String(b, Charsets.UTF_8)
    }

    private fun inflate(data: ByteArray, expected: Int): ByteArray? {
        val inflater = Inflater(true)
        return try {
            inflater.setInput(data)
            val out = ByteArray(expected)
            var n = 0
            while (n < expected && !inflater.finished()) {
                val r = inflater.inflate(out, n, expected - n)
                if (r == 0 && (inflater.needsInput() || inflater.needsDictionary())) break
                n += r
            }
            if (n == expected) out else null
        } catch (_: Exception) {
            null
        } finally {
            inflater.end()
        }
    }
}
