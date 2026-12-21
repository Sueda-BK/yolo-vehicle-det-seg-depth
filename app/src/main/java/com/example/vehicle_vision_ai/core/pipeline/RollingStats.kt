package com.example.vehicle_vision_ai.core.pipeline

/**
 * Kayan pencereli performans istatistikleri (monotonik saat). Paralel model süreleri toplanıp
 * toplam süre diye verilmez: toplam süre, karenin işlenmeye başladığı andan sonucun yayınlandığı
 * ana kadar ayrı ölçülür; uçtan uca gecikme ise kare yakalama anından yayına kadardır.
 */
class RollingStats(private val windowNanos: Long = 3_000_000_000L) {

    data class Sample(
        val publishNanos: Long,
        val captureNanos: Long,
        val processingMillis: Double,
        val firstModelMillis: Double,
        val secondModelMillis: Double?
    )

    data class Snapshot(
        val processedFps: Double,
        val avgProcessingMillis: Double,
        val avgFirstModelMillis: Double,
        val avgSecondModelMillis: Double?,
        val avgEndToEndMillis: Double,
        val processedFrames: Long,
        val droppedFrames: Long,
        val droppedRatio: Double
    ) {
        companion object {
            val EMPTY = Snapshot(0.0, 0.0, 0.0, null, 0.0, 0, 0, 0.0)
        }
    }

    private val samples = ArrayDeque<Sample>()
    private var processed = 0L

    @Synchronized
    fun record(sample: Sample) {
        samples.addLast(sample)
        processed++
        while (samples.size > 1 && sample.publishNanos - samples.first().publishNanos > windowNanos) samples.removeFirst()
    }

    @Synchronized
    fun reset() {
        samples.clear()
        processed = 0
    }

    @Synchronized
    fun snapshot(droppedFrames: Long): Snapshot {
        if (samples.isEmpty()) return Snapshot.EMPTY.copy(droppedFrames = droppedFrames)
        val fps = if (samples.size >= 2) {
            val span = samples.last().publishNanos - samples.first().publishNanos
            if (span > 0) (samples.size - 1) * 1e9 / span else 0.0
        } else 0.0
        val second = samples.mapNotNull { it.secondModelMillis }
        val total = processed + droppedFrames
        return Snapshot(
            processedFps = fps,
            avgProcessingMillis = samples.map { it.processingMillis }.average(),
            avgFirstModelMillis = samples.map { it.firstModelMillis }.average(),
            avgSecondModelMillis = if (second.isEmpty()) null else second.average(),
            avgEndToEndMillis = samples.map { (it.publishNanos - it.captureNanos) / 1e6 }.average(),
            processedFrames = processed,
            droppedFrames = droppedFrames,
            droppedRatio = if (total > 0) droppedFrames.toDouble() / total else 0.0
        )
    }
}
