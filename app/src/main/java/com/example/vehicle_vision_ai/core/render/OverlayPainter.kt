package com.example.vehicle_vision_ai.core.render

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import com.example.vehicle_vision_ai.core.analysis.AnalysisResult
import com.example.vehicle_vision_ai.core.analysis.OverlayState
import com.example.vehicle_vision_ai.core.depth.DepthRange
import com.example.vehicle_vision_ai.core.depth.DepthScale
import com.example.vehicle_vision_ai.core.depth.DistanceText
import com.example.vehicle_vision_ai.core.depth.VehicleDistance
import com.example.vehicle_vision_ai.core.geometry.FitRect
import com.example.vehicle_vision_ai.core.geometry.LetterboxSpec
import com.example.vehicle_vision_ai.core.tracking.OverlayMotion
import com.example.vehicle_vision_ai.core.tracking.Shift
import com.example.vehicle_vision_ai.core.yolo.BoxF
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Ortak çizim katmanı: ekran (Compose nativeCanvas), PNG dışa aktarma ve MP4 kodlayıcı aynı
 * kodu kullanır. Arayüz düğmeleri, kayıt göstergesi veya sistem çubukları burada çizilmez.
 * Paint nesneleri iş parçacığı güvenli olmadığından her tüketici kendi örneğini kullanır.
 */
class OverlayPainter(private val density: Float) {

    private fun dp(v: Float) = v * density

    private val bitmapPaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
    private val overlayPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeJoin = Paint.Join.ROUND; strokeCap = Paint.Cap.ROUND
    }
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = WHITE; typeface = Typeface.DEFAULT }
    private val bold = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = WHITE; typeface = Typeface.DEFAULT_BOLD }
    private val path = Path()

    /** Görüntünün panel içinde (ContentScale.Fit) çizildiği dikdörtgen. */
    fun imageRect(dest: RectF, srcW: Int, srcH: Int): RectF {
        val f = FitRect.fit(dest.width(), dest.height(), srcW, srcH)
        return RectF(dest.left + f.left, dest.top + f.top, dest.left + f.left + f.width, dest.top + f.top + f.height)
    }

    private class Mapper(val lb: LetterboxSpec, val img: RectF, val srcW: Int, val srcH: Int) {
        val kx = img.width() / srcW
        val ky = img.height() / srcH
        fun x(mx: Float) = img.left + (mx - lb.padLeft) / lb.scaleX * kx
        fun y(my: Float) = img.top + (my - lb.padTop) / lb.scaleY * ky
        fun srcX(sx: Float) = img.left + sx * kx
        fun srcY(sy: Float) = img.top + sy * ky
        fun rect(b: BoxF) = RectF(x(b.x1), y(b.y1), x(b.x2), y(b.y2))
    }

    // ------------------------------------------------------------------ paneller

    /**
     * Üst panel: RGB + mod çıktısı (kutular / maskeler+konturlar / araç dolgusu+konturlar+işaret).
     * [background] verilirse (canlı akıcı önizleme) RGB olarak o kare çizilir, katmanlar son analiz
     * sonucundan gelir; boyutlar uyuşmazsa katman çizilmez.
     */
    fun drawImagePanel(
        c: Canvas, dest: RectF, r: AnalysisResult, s: OverlayState,
        background: Bitmap? = null, motion: OverlayMotion? = null
    ) {
        c.save()
        c.clipRect(dest)
        val img = imageRect(dest, r.frame.width, r.frame.height)
        val bg = background ?: r.frame.bitmap
        c.drawBitmap(bg, null, img, bitmapPaint)
        if (bg.width != r.frame.width || bg.height != r.frame.height) {
            c.restore()
            return
        }
        val m = Mapper(r.letterbox, img, r.frame.width, r.frame.height)
        // Hareket kaydırması yalnızca akıcı önizlemede ve bu sonuca aitse uygulanır.
        val mo = motion?.takeIf { background != null && it.resultFrameId == r.frame.meta.frameId }
        when (r) {
            is AnalysisResult.Detection -> drawDetections(c, r, m, mo)
            is AnalysisResult.Segmentation -> drawSegmentation(c, r, m, mo)
            is AnalysisResult.Depth -> drawDepthOverlay(c, r, s, m, withCard = true, mo = mo)
        }
        c.restore()
    }

    /** Analiz sonucu yokken yalnızca kamera karesi. */
    fun drawPlainImage(c: Canvas, dest: RectF, bitmap: Bitmap) {
        c.save()
        c.clipRect(dest)
        c.drawBitmap(bitmap, null, imageRect(dest, bitmap.width, bitmap.height), bitmapPaint)
        c.restore()
    }

    /** Alt panel: aynı karenin tüm sahne derinlik haritası + seçili araç konturu ve işareti. */
    fun drawDepthPanel(c: Canvas, dest: RectF, r: AnalysisResult.Depth, s: OverlayState) {
        c.save()
        c.clipRect(dest)
        val img = imageRect(dest, r.frame.width, r.frame.height)
        c.drawBitmap(r.depthMap, null, img, bitmapPaint)
        val m = Mapper(r.letterbox, img, r.frame.width, r.frame.height)
        val sel = r.vehicles.firstOrNull { it.id == s.selectedVehicleId }
        if (sel != null) {
            drawContours(c, sel.contours, m, SELECTED_OUTER, dp(6f))
            drawContours(c, sel.contours, m, WHITE, dp(3.5f))
            drawContours(c, sel.contours, m, SELECTED_OUTER, dp(1.2f))
            val meas = s.measurement
            if (meas is VehicleDistance.Measured) drawMarker(c, m.srcX(meas.source.x), m.srcY(meas.source.y))
        }
        c.restore()
    }

    /**
     * Görünür lejant: Yakın (kırmızı) → Uzak (mavi), bu karenin aralığına göre metre etiketleri
     * (logaritmik konumlar). Otomatik modda "oto", sabit modda "sabit" yazar; geçersiz = gri.
     */
    fun drawLegend(c: Canvas, dest: RectF, range: DepthRange) {
        val pad = dp(10f)
        text.textSize = dp(11f)
        val barTop = dest.top + dp(4f)
        val barH = max(dp(8f), dest.height() * 0.28f)
        val labelW = text.measureText("Yakın") + dp(8f)
        val farW = text.measureText("Uzak") + dp(8f)
        val bar = RectF(dest.left + pad + labelW, barTop, dest.right - pad - farW, barTop + barH)
        if (bar.width() <= 0) return
        val steps = 160
        val stepW = bar.width() / steps
        for (i in 0 until steps) {
            fill.color = DepthScale.colorFor(DepthScale.metersAt((i + 0.5f) / steps, range), range)
            c.drawRect(bar.left + i * stepW, bar.top, bar.left + (i + 1) * stepW + 0.5f, bar.bottom, fill)
        }
        text.color = WHITE
        c.drawText("Yakın", dest.left + pad, bar.centerY() + text.textSize / 3f, text)
        c.drawText("Uzak", bar.right + dp(8f), bar.centerY() + text.textSize / 3f, text)
        text.color = LIGHT_GREY
        text.textSize = dp(10f)
        val labelY = bar.bottom + dp(12f)
        for (k in 0..4) {
            val pos = k / 4f
            val meters = DepthScale.metersAt(pos, range)
            val label = buildString {
                append(DistanceText.meters(meters))
                if (k == 4 && !range.adaptive) append("+")
            }
            val w = text.measureText(label)
            val x = bar.left + bar.width() * pos
            c.drawText(label, (x - w / 2f).coerceIn(bar.left, bar.right - w), labelY, text)
        }
        // Mod etiketi ve geçersiz değer örneği (solda, etiketlerle çakışmaz)
        val mode = if (range.adaptive) "oto" else "sabit"
        c.drawText(mode, dest.left + pad, labelY, text)
        val sw = dp(8f)
        val gy = labelY + dp(4f)
        if (gy + sw <= dest.bottom) {
            fill.color = DepthScale.INVALID_ARGB
            c.drawRect(dest.left + pad, gy, dest.left + pad + sw, gy + sw, fill)
            c.drawText("geçersiz", dest.left + pad + sw + dp(4f), gy + sw - dp(1f), text)
        }
        text.color = WHITE
    }

    // ------------------------------------------------------------------ bileşik çıktı

    /** PNG/MP4 için bileşik kare: Depth'te üstte RGB (%65), altta harita (%35) ve lejant. */
    fun drawComposite(c: Canvas, width: Int, height: Int, r: AnalysisResult, s: OverlayState) {
        c.drawColor(BACKGROUND)
        val m = dp(6f)
        if (r is AnalysisResult.Depth) {
            val legendH = dp(44f)
            val avail = height - legendH - 3 * m
            val rgbH = avail * 0.65f
            val top = RectF(m, m, width - m, m + rgbH)
            val bottom = RectF(m, top.bottom + m, width - m, top.bottom + m + (avail - rgbH))
            drawImagePanel(c, top, r, s)
            drawDepthPanel(c, bottom, r, s)
            drawLegend(c, RectF(m, bottom.bottom + m / 2f, width - m, height.toFloat() - m / 2f), r.range)
        } else {
            drawImagePanel(c, RectF(0f, 0f, width.toFloat(), height.toFloat()), r, s)
        }
    }

    /** "Sonucu indir" / "Kareyi indir" PNG'si: kaynak oranına göre boşluksuz bileşik. */
    fun renderComposite(r: AnalysisResult): Pair<Int, Int> {
        val w = r.frame.width.coerceIn(720, 1440)
        val rgbH = (w.toFloat() * r.frame.height / r.frame.width).roundToInt()
        return if (r is AnalysisResult.Depth) {
            val mapH = (rgbH * 35f / 65f).roundToInt()
            w to (rgbH + mapH + (dp(44f) + dp(6f) * 3).roundToInt())
        } else w to rgbH
    }

    fun renderCompositeBitmap(r: AnalysisResult, s: OverlayState): Bitmap {
        val (w, h) = renderComposite(r)
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        drawComposite(Canvas(bmp), w, h, r, s)
        return bmp
    }

    /** "Derinlik haritasını indir": ayrı PNG (harita + seçili işaret + lejant). */
    fun renderDepthMapBitmap(r: AnalysisResult.Depth, s: OverlayState): Bitmap {
        val w = r.frame.width.coerceIn(720, 1440)
        val mapH = (w.toFloat() * r.frame.height / r.frame.width).roundToInt()
        val legendH = dp(44f).roundToInt()
        val bmp = Bitmap.createBitmap(w, mapH + legendH, Bitmap.Config.ARGB_8888)
        val c = Canvas(bmp)
        c.drawColor(BACKGROUND)
        drawDepthPanel(c, RectF(0f, 0f, w.toFloat(), mapH.toFloat()), r, s)
        drawLegend(c, RectF(0f, mapH.toFloat(), w.toFloat(), (mapH + legendH).toFloat()), r.range)
        return bmp
    }

    // ------------------------------------------------------------------ mod çizimleri

    /** Nesneyi kaymasıyla çizer (kaynak piksel → ekran). */
    private inline fun shifted(c: Canvas, sh: Shift?, m: Mapper, block: () -> Unit) {
        if (sh == null || (sh.dx == 0f && sh.dy == 0f)) { block(); return }
        c.save()
        c.translate(sh.dx * m.kx, sh.dy * m.ky)
        block()
        c.restore()
    }

    private fun shiftedRect(rect: RectF, sh: Shift?, m: Mapper): RectF =
        if (sh == null) rect else RectF(rect.left + sh.dx * m.kx, rect.top + sh.dy * m.ky, rect.right + sh.dx * m.kx, rect.bottom + sh.dy * m.ky)

    private fun drawDetections(c: Canvas, r: AnalysisResult.Detection, m: Mapper, mo: OverlayMotion?) {
        for ((i, b) in r.boxes.withIndex()) {
            val rect = shiftedRect(m.rect(b.box), mo?.objectShifts?.getOrNull(i), m)
            stroke.color = OUTLINE; stroke.strokeWidth = dp(4f)
            c.drawRect(rect, stroke)
            stroke.color = b.argb; stroke.strokeWidth = dp(2.5f)
            c.drawRect(rect, stroke)
            drawTag(c, "${b.label} ${(b.score * 100).roundToInt()}%", rect.left, rect.top, b.argb, m.img)
        }
    }

    private fun drawSegmentation(c: Canvas, r: AnalysisResult.Segmentation, m: Mapper, mo: OverlayMotion?) {
        overlayPaint.alpha = (0.45f * 255).roundToInt()
        c.drawBitmap(r.maskOverlay, null, shiftedRect(m.img, mo?.dominant, m), overlayPaint)
        for ((i, o) in r.objects.withIndex()) {
            shifted(c, mo?.objectShifts?.getOrNull(i), m) {
                drawContours(c, o.contours, m, OUTLINE, dp(4f))
                drawContours(c, o.contours, m, o.argb, dp(2.5f))
            }
        }
        for ((i, o) in r.objects.withIndex()) {
            val rect = shiftedRect(m.rect(o.instance.box), mo?.objectShifts?.getOrNull(i), m)
            drawTag(c, "${o.label} ${(o.instance.score * 100).roundToInt()}%", rect.left, rect.top, o.argb, m.img)
        }
    }

    private fun drawDepthOverlay(c: Canvas, r: AnalysisResult.Depth, s: OverlayState, m: Mapper, withCard: Boolean, mo: OverlayMotion? = null) {
        overlayPaint.alpha = (s.fillOpacity.coerceIn(0f, 1f) * 255).roundToInt()
        c.drawBitmap(r.vehicleFill, null, shiftedRect(m.img, mo?.dominant, m), overlayPaint)
        for ((i, v) in r.vehicles.withIndex()) {
            if (v.id == s.selectedVehicleId) continue
            shifted(c, mo?.objectShifts?.getOrNull(i), m) {
                drawContours(c, v.contours, m, OUTLINE, dp(4f))
                drawContours(c, v.contours, m, WHITE, dp(2.5f))
            }
        }
        val selIndex = r.vehicles.indexOfFirst { it.id == s.selectedVehicleId }
        if (selIndex < 0) return
        val sel = r.vehicles[selIndex]
        val sh = mo?.objectShifts?.getOrNull(selIndex)
        // Seçili araç: daha kalın çift kontur
        shifted(c, sh, m) {
            drawContours(c, sel.contours, m, SELECTED_OUTER, dp(7f))
            drawContours(c, sel.contours, m, WHITE, dp(4.5f))
            drawContours(c, sel.contours, m, SELECTED_OUTER, dp(1.5f))
        }
        if (!withCard) return
        val ox = (sh?.dx ?: 0f) * m.kx
        val oy = (sh?.dy ?: 0f) * m.ky
        when (val meas = s.measurement) {
            is VehicleDistance.Measured -> {
                val px = m.srcX(meas.source.x) + ox
                val py = m.srcY(meas.source.y) + oy
                drawMarker(c, px, py)
                drawCard(
                    c, m.img, px, py,
                    DistanceText.distanceTitle(meas.meters),
                    DistanceText.subtitle(meas.meters, meas.lowConfidence).split("\n")
                )
            }
            VehicleDistance.NoValidSamples -> {
                val rect = shiftedRect(m.rect(sel.obj.box), sh, m)
                drawCard(c, m.img, rect.centerX(), rect.top + dp(18f), "Bu araç için geçerli mesafe bulunamadı", emptyList())
            }
            null -> Unit
        }
    }

    private fun drawContours(c: Canvas, polys: List<FloatArray>, m: Mapper, color: Int, width: Float) {
        stroke.color = color
        stroke.strokeWidth = width
        path.reset()
        for (p in polys) {
            if (p.size < 6) continue
            path.moveTo(m.x(p[0]), m.y(p[1]))
            var i = 2
            while (i < p.size) { path.lineTo(m.x(p[i]), m.y(p[i + 1])); i += 2 }
            path.close()
        }
        c.drawPath(path, stroke)
    }

    /** Kontrastlı halka + merkez nokta. */
    private fun drawMarker(c: Canvas, x: Float, y: Float) {
        stroke.color = OUTLINE; stroke.strokeWidth = dp(5f)
        c.drawCircle(x, y, dp(11f), stroke)
        stroke.color = WHITE; stroke.strokeWidth = dp(2.5f)
        c.drawCircle(x, y, dp(11f), stroke)
        fill.color = OUTLINE
        c.drawCircle(x, y, dp(4f), fill)
        fill.color = MARKER_DOT
        c.drawCircle(x, y, dp(2.8f), fill)
    }

    /** Okunaklı kart; görüntü dışına taşmaz ve işaretin üzerini kapatmaz. */
    private fun drawCard(c: Canvas, bounds: RectF, px: Float, py: Float, title: String, lines: List<String>) {
        val pad = dp(8f)
        bold.textSize = dp(16f)
        text.textSize = dp(11.5f)
        text.color = LIGHT_GREY
        val maxW = bounds.width() - dp(8f)
        val fittedTitle = ellipsize(title, bold, maxW - 2 * pad)
        val fittedLines = lines.map { ellipsize(it, text, maxW - 2 * pad) }
        val w = min(maxW, max(bold.measureText(fittedTitle), fittedLines.maxOfOrNull { text.measureText(it) } ?: 0f) + 2 * pad)
        val h = pad * 2 + bold.textSize + fittedLines.size * (text.textSize + dp(4f))
        val ring = dp(16f)
        val gap = dp(6f)
        val candidates = listOf(
            RectF(px - w / 2, py - ring - gap - h, px + w / 2, py - ring - gap),     // üst
            RectF(px - w / 2, py + ring + gap, px + w / 2, py + ring + gap + h),     // alt
            RectF(px + ring + gap, py - h / 2, px + ring + gap + w, py + h / 2),     // sağ
            RectF(px - ring - gap - w, py - h / 2, px - ring - gap, py + h / 2)      // sol
        ).map { shiftInside(it, bounds) }
        val marker = RectF(px - ring, py - ring, px + ring, py + ring)
        val box = candidates.firstOrNull { !RectF.intersects(it, marker) } ?: candidates.first()
        fill.color = CARD_BG
        c.drawRoundRect(box, dp(8f), dp(8f), fill)
        stroke.color = CARD_BORDER; stroke.strokeWidth = dp(1f)
        c.drawRoundRect(box, dp(8f), dp(8f), stroke)
        var baseline = box.top + pad + bold.textSize * 0.85f
        c.drawText(fittedTitle, box.left + pad, baseline, bold)
        for (l in fittedLines) {
            baseline += text.textSize + dp(4f)
            c.drawText(l, box.left + pad, baseline, text)
        }
        text.color = WHITE
    }

    private fun drawTag(c: Canvas, label: String, x: Float, y: Float, color: Int, bounds: RectF) {
        text.textSize = dp(11f)
        text.color = WHITE
        val pad = dp(4f)
        val w = text.measureText(label) + 2 * pad
        val h = text.textSize + 2 * pad
        val r = shiftInside(RectF(x, y - h, x + w, y), bounds)
        fill.color = (color and 0x00FFFFFF) or (0xE0 shl 24)
        c.drawRoundRect(r, dp(4f), dp(4f), fill)
        c.drawText(label, r.left + pad, r.bottom - pad - dp(1f), text)
    }

    private fun shiftInside(r: RectF, b: RectF): RectF {
        val dx = when {
            r.width() >= b.width() -> b.left - r.left
            r.left < b.left -> b.left - r.left
            r.right > b.right -> b.right - r.right
            else -> 0f
        }
        val dy = when {
            r.height() >= b.height() -> b.top - r.top
            r.top < b.top -> b.top - r.top
            r.bottom > b.bottom -> b.bottom - r.bottom
            else -> 0f
        }
        return RectF(r.left + dx, r.top + dy, r.right + dx, r.bottom + dy)
    }

    private fun ellipsize(s: String, p: Paint, maxW: Float): String {
        if (maxW <= 0f || p.measureText(s) <= maxW) return s
        var end = s.length
        while (end > 1 && p.measureText(s, 0, end) + p.measureText("…") > maxW) end--
        return s.substring(0, end) + "…"
    }

    companion object {
        const val BACKGROUND = 0xFF0F172A.toInt()
        const val WHITE = 0xFFFFFFFF.toInt()
        const val OUTLINE = 0xE6000000.toInt()
        const val SELECTED_OUTER = 0xFF0B1020.toInt()
        const val LIGHT_GREY = 0xFFE0E0E0.toInt()
        const val CARD_BG = 0xEB0F172A.toInt()
        const val CARD_BORDER = 0x66FFFFFF
        const val MARKER_DOT = 0xFFFFEB3B.toInt()
    }
}
