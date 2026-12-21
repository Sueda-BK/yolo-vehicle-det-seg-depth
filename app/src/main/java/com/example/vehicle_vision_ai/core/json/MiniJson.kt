package com.example.vehicle_vision_ai.core.json

/**
 * Küçük, bağımlılıksız JSON ayrıştırıcı. Model metadata'sı (Ultralytics metadata.json) ve
 * isteğe bağlı yan JSON dosyalarını okumak için kullanılır. Android org.json yerine saf Kotlin
 * olduğundan JVM birim testlerinde de aynen çalışır.
 *
 * Sonuç tipleri: Map<String, Any?>, List<Any?>, String, Double, Long, Boolean, null.
 */
object MiniJson {

    class JsonParseException(message: String) : IllegalArgumentException(message)

    fun parse(text: String): Any? {
        val p = Parser(text)
        p.skipWs()
        val v = p.readValue()
        p.skipWs()
        if (!p.atEnd()) throw JsonParseException("JSON sonunda beklenmeyen veri (konum ${p.pos})")
        return v
    }

    @Suppress("UNCHECKED_CAST")
    fun parseObject(text: String): Map<String, Any?> =
        parse(text) as? Map<String, Any?> ?: throw JsonParseException("JSON kökü bir nesne değil")

    private class Parser(val s: String) {
        var pos = 0

        fun atEnd() = pos >= s.length

        fun skipWs() {
            while (pos < s.length && s[pos].isWhitespace()) pos++
        }

        fun readValue(): Any? {
            if (atEnd()) throw JsonParseException("Beklenmeyen JSON sonu")
            return when (val c = s[pos]) {
                '{' -> readObject()
                '[' -> readArray()
                '"' -> readString()
                't' -> literal("true", true)
                'f' -> literal("false", false)
                'n' -> literal("null", null)
                else -> if (c == '-' || c.isDigit()) readNumber()
                else throw JsonParseException("Beklenmeyen karakter '$c' (konum $pos)")
            }
        }

        private fun literal(word: String, value: Any?): Any? {
            if (!s.startsWith(word, pos)) throw JsonParseException("Geçersiz literal (konum $pos)")
            pos += word.length
            return value
        }

        private fun readObject(): Map<String, Any?> {
            val out = LinkedHashMap<String, Any?>()
            pos++ // {
            skipWs()
            if (!atEnd() && s[pos] == '}') { pos++; return out }
            while (true) {
                skipWs()
                if (atEnd() || s[pos] != '"') throw JsonParseException("Nesne anahtarı bekleniyor (konum $pos)")
                val key = readString()
                skipWs()
                if (atEnd() || s[pos] != ':') throw JsonParseException("':' bekleniyor (konum $pos)")
                pos++
                skipWs()
                out[key] = readValue()
                skipWs()
                if (atEnd()) throw JsonParseException("Nesne kapanmadı")
                when (s[pos]) {
                    ',' -> pos++
                    '}' -> { pos++; return out }
                    else -> throw JsonParseException("',' veya '}' bekleniyor (konum $pos)")
                }
            }
        }

        private fun readArray(): List<Any?> {
            val out = ArrayList<Any?>()
            pos++ // [
            skipWs()
            if (!atEnd() && s[pos] == ']') { pos++; return out }
            while (true) {
                skipWs()
                out.add(readValue())
                skipWs()
                if (atEnd()) throw JsonParseException("Dizi kapanmadı")
                when (s[pos]) {
                    ',' -> pos++
                    ']' -> { pos++; return out }
                    else -> throw JsonParseException("',' veya ']' bekleniyor (konum $pos)")
                }
            }
        }

        private fun readString(): String {
            val sb = StringBuilder()
            pos++ // "
            while (true) {
                if (atEnd()) throw JsonParseException("Metin kapanmadı")
                val c = s[pos++]
                when (c) {
                    '"' -> return sb.toString()
                    '\\' -> {
                        if (atEnd()) throw JsonParseException("Kaçış dizisi yarım")
                        when (val e = s[pos++]) {
                            '"' -> sb.append('"')
                            '\\' -> sb.append('\\')
                            '/' -> sb.append('/')
                            'b' -> sb.append('\b')
                            'f' -> sb.append('\u000C')
                            'n' -> sb.append('\n')
                            'r' -> sb.append('\r')
                            't' -> sb.append('\t')
                            'u' -> {
                                if (pos + 4 > s.length) throw JsonParseException("\\u kaçışı yarım")
                                sb.append(s.substring(pos, pos + 4).toInt(16).toChar())
                                pos += 4
                            }
                            else -> throw JsonParseException("Geçersiz kaçış '\\$e'")
                        }
                    }
                    else -> sb.append(c)
                }
            }
        }

        private fun readNumber(): Any {
            val start = pos
            if (s[pos] == '-') pos++
            while (pos < s.length && (s[pos].isDigit() || s[pos] in ".eE+-")) pos++
            val token = s.substring(start, pos)
            val isInt = token.none { it == '.' || it == 'e' || it == 'E' }
            return if (isInt) token.toLongOrNull() ?: token.toDouble()
            else token.toDoubleOrNull() ?: throw JsonParseException("Geçersiz sayı '$token'")
        }
    }
}
