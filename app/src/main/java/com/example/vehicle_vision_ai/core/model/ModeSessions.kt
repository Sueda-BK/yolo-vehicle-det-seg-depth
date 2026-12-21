package com.example.vehicle_vision_ai.core.model

import com.example.vehicle_vision_ai.core.analysis.PreparedFrame
import com.example.vehicle_vision_ai.core.depth.DepthGrid
import com.example.vehicle_vision_ai.core.session.GuardedRunner
import com.example.vehicle_vision_ai.core.session.ModeSession
import com.example.vehicle_vision_ai.core.util.BitmapUtils
import com.example.vehicle_vision_ai.core.yolo.SegInstance
import com.example.vehicle_vision_ai.core.yolo.YoloCandidate
import com.example.vehicle_vision_ai.core.yolo.YoloDecoder
import com.example.vehicle_vision_ai.core.yolo.YoloThresholds

/** OBJECT_DETECTION oturumu: yalnızca tespit modeli. */
class DetectionSession(
    sessionId: Long,
    private val runner: GuardedRunner<LiteRtRunner>,
    val spec: ResolvedModelSpec
) : ModeSession(sessionId, "Object Detection", listOf(runner)) {

    suspend fun detect(frame: PreparedFrame, t: YoloThresholds): List<YoloCandidate> = runner.use { r ->
        BitmapUtils.fillInput(frame.pixels, r.inputBuffer(), spec.inputLayout)
        r.run()
        YoloDecoder.decodeDetections(spec, r.readOutput(spec.predsOutputIndex), frame.letterbox, t)
    }
}

/** INSTANCE_SEGMENTATION oturumu: yalnızca aktif segmentasyon modeli. */
class SegmentationSession(
    sessionId: Long,
    private val runner: GuardedRunner<LiteRtRunner>,
    val spec: ResolvedModelSpec
) : ModeSession(sessionId, "Segmentation", listOf(runner)) {

    suspend fun segment(frame: PreparedFrame, t: YoloThresholds): List<SegInstance> =
        runSegmentation(runner, spec, frame, t)
}

/**
 * DEPTH_ESTIMATION oturumu: iki bağımsız Interpreter, ayrı giriş/çıkış tamponları ve ayrı
 * çıkarım kilitleri. İki çağrı aynı kilit altında çalışmaz; böylece aynı kare için paralel
 * yürütülebilir.
 */
class DepthSession(
    sessionId: Long,
    private val segRunner: GuardedRunner<LiteRtRunner>,
    val segSpec: ResolvedModelSpec,
    private val depthRunner: GuardedRunner<LiteRtRunner>,
    val depthSpec: ResolvedModelSpec
) : ModeSession(sessionId, "Depth Estimation", listOf(segRunner, depthRunner)) {

    suspend fun segment(frame: PreparedFrame, t: YoloThresholds): List<SegInstance> =
        runSegmentation(segRunner, segSpec, frame, t)

    /**
     * Sabit FLOAT32 [1,3,640,640] NCHW giriş, çıkış [1,1,640,640] satır öncelikli metre.
     * EXP ve kalibrasyon grafikte uygulanmış; burada ikinci exp, ters derinlik, sigmoid, ölçek
     * veya düzeltme uygulanmaz.
     */
    suspend fun estimateDepth(frame: PreparedFrame): DepthGrid = depthRunner.use { r ->
        BitmapUtils.fillInput(frame.pixels, r.inputBuffer(), depthSpec.inputLayout)
        r.run()
        val values = r.copyOutput(depthSpec.depthOutputIndex)
        DepthGrid(depthSpec.depthWidth, depthSpec.depthHeight, values, frame.letterbox)
    }
}

private suspend fun runSegmentation(
    runner: GuardedRunner<LiteRtRunner>,
    spec: ResolvedModelSpec,
    frame: PreparedFrame,
    t: YoloThresholds
): List<SegInstance> = runner.use { r ->
    BitmapUtils.fillInput(frame.pixels, r.inputBuffer(), spec.inputLayout)
    r.run()
    val preds = r.readOutput(spec.predsOutputIndex)
    val proto = r.readOutput(spec.protoOutputIndex)
    YoloDecoder.decodeSegmentation(spec, preds, proto, frame.letterbox, t)
}
