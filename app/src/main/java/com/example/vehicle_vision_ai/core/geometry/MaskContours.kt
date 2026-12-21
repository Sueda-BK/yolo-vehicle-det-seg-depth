package com.example.vehicle_vision_ai.core.geometry

import com.example.vehicle_vision_ai.core.yolo.InstanceMask
import kotlin.math.abs
import kotlin.math.hypot

/**
 * İkili maskenin gerçek siluetini kapalı çokgenler olarak çıkarır (kutu değil). Köşeler piksel
 * kenarlarındadır (model düzlemi). Her çokgen [x0,y0,x1,y1,...] biçiminde FloatArray'dir.
 * Merdiven görünümünü azaltmak için Ramer–Douglas–Peucker sadeleştirmesi uygulanır; bu yalnızca
 * görsel çizim içindir, ölçüm maskeyi değiştirmez.
 */
object MaskContours {

    fun trace(mask: InstanceMask, thresholdByte: Int, simplifyEpsilon: Float = 0.8f, minVertices: Int = 3): List<FloatArray> {
        val w = mask.width
        val h = mask.height
        if (w == 0 || h == 0) return emptyList()
        fun on(x: Int, y: Int) = x in 0 until w && y in 0 until h &&
            (mask.prob[y * w + x].toInt() and 0xFF) >= thresholdByte
        val stride = w + 1
        fun key(x: Int, y: Int) = y * stride + x

        // Yönlü kenarlar (içerisi sağda kalacak şekilde, saat yönünde). Bir köşeden en fazla 2 çıkış.
        val out1 = HashMap<Int, Int>()
        val out2 = HashMap<Int, Int>()
        var edgeCount = 0
        fun addEdge(ax: Int, ay: Int, bx: Int, by: Int) {
            val k = key(ax, ay)
            val v = key(bx, by)
            if (!out1.containsKey(k)) out1[k] = v else out2[k] = v
            edgeCount++
        }
        for (y in 0 until h) for (x in 0 until w) {
            if (!on(x, y)) continue
            if (!on(x, y - 1)) addEdge(x, y, x + 1, y)
            if (!on(x + 1, y)) addEdge(x + 1, y, x + 1, y + 1)
            if (!on(x, y + 1)) addEdge(x + 1, y + 1, x, y + 1)
            if (!on(x - 1, y)) addEdge(x, y + 1, x, y)
        }
        if (edgeCount == 0) return emptyList()

        fun takeEdge(from: Int): Int? {
            out1[from]?.let { out1.remove(from); out2.remove(from)?.let { o -> out1[from] = o }; return it }
            return null
        }

        val polygons = ArrayList<FloatArray>()
        while (out1.isNotEmpty()) {
            val start = out1.keys.first()
            val pts = ArrayList<Int>()
            var cur = start
            var guard = 0
            while (true) {
                pts.add(cur)
                val next = takeEdge(cur) ?: break
                cur = next
                if (cur == start) break
                if (++guard > edgeCount + 4) break
            }
            if (pts.size < minVertices) continue
            val raw = FloatArray(pts.size * 2)
            for (i in pts.indices) {
                raw[2 * i] = (pts[i] % stride + mask.left).toFloat()
                raw[2 * i + 1] = (pts[i] / stride + mask.top).toFloat()
            }
            val simplified = removeCollinear(raw).let { if (simplifyEpsilon > 0f) simplifyClosed(it, simplifyEpsilon) else it }
            if (simplified.size / 2 >= minVertices) polygons.add(simplified)
        }
        return polygons
    }

    private fun removeCollinear(p: FloatArray): FloatArray {
        val n = p.size / 2
        if (n < 4) return p
        val keep = ArrayList<Int>()
        for (i in 0 until n) {
            val a = (i - 1 + n) % n
            val b = (i + 1) % n
            val cross = (p[2 * i] - p[2 * a]) * (p[2 * b + 1] - p[2 * a + 1]) - (p[2 * i + 1] - p[2 * a + 1]) * (p[2 * b] - p[2 * a])
            if (abs(cross) > 1e-6f) keep.add(i)
        }
        if (keep.size < 3) return p
        return FloatArray(keep.size * 2) { j -> p[2 * keep[j / 2] + (j % 2)] }
    }

    /** Kapalı çokgen için RDP: en uzak iki köşeden bölüp her yarıyı sadeleştirir. */
    fun simplifyClosed(p: FloatArray, epsilon: Float): FloatArray {
        val n = p.size / 2
        if (n <= 4) return p
        var far = 0
        var best = -1f
        for (i in 1 until n) {
            val d = hypot(p[2 * i] - p[0], p[2 * i + 1] - p[1])
            if (d > best) { best = d; far = i }
        }
        val keep = BooleanArray(n)
        keep[0] = true; keep[far] = true
        rdp(p, 0, far, epsilon, keep)
        rdp(p, far, n, epsilon, keep)
        val idx = (0 until n).filter { keep[it] }
        if (idx.size < 3) return p
        return FloatArray(idx.size * 2) { j -> p[2 * idx[j / 2] + (j % 2)] }
    }

    private fun rdp(p: FloatArray, s: Int, e: Int, eps: Float, keep: BooleanArray) {
        val n = p.size / 2
        if (e - s < 2) return
        val ax = p[2 * s]; val ay = p[2 * s + 1]
        val ei = e % n
        val bx = p[2 * ei]; val by = p[2 * ei + 1]
        val len = hypot(bx - ax, by - ay)
        var maxD = -1f
        var idx = -1
        for (i in s + 1 until e) {
            val px = p[2 * i]; val py = p[2 * i + 1]
            val d = if (len < 1e-6f) hypot(px - ax, py - ay) else abs((bx - ax) * (ay - py) - (ax - px) * (by - ay)) / len
            if (d > maxD) { maxD = d; idx = i }
        }
        if (maxD > eps && idx > 0) {
            keep[idx] = true
            rdp(p, s, idx, eps, keep)
            rdp(p, idx, e, eps, keep)
        }
    }
}
