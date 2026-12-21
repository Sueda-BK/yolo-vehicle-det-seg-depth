package com.example.vehicle_vision_ai.core.analysis

import com.example.vehicle_vision_ai.core.depth.DepthRangePolicy
import com.example.vehicle_vision_ai.core.depth.DepthScale
import com.example.vehicle_vision_ai.core.depth.MaskedObject
import com.example.vehicle_vision_ai.core.geometry.LetterboxSpec
import com.example.vehicle_vision_ai.core.geometry.MaskContours
import com.example.vehicle_vision_ai.core.model.BuiltInProfiles
import com.example.vehicle_vision_ai.core.model.ClassPalette
import com.example.vehicle_vision_ai.core.model.Colormaps
import com.example.vehicle_vision_ai.core.model.DepthSession
import com.example.vehicle_vision_ai.core.model.DetectionSession
import com.example.vehicle_vision_ai.core.model.SegmentationSession
import com.example.vehicle_vision_ai.core.pipeline.ParallelRunner
import com.example.vehicle_vision_ai.core.session.ModeSession
import com.example.vehicle_vision_ai.core.util.BitmapUtils
import com.example.vehicle_vision_ai.core.yolo.InstanceMask
import com.example.vehicle_vision_ai.feature.segmentation.YoloSegProcessor
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Bir kaynak kareyi aktif mod oturumuyla işler. Depth modunda segmentasyon ve derinlik aynı
 * letterbox piksellerinden, async(Dispatchers.Default) ile birlikte başlatılır ve ikisi de
 * beklenir; sonuçlar tek birleşik nesnede döner.
 */
/** Hangi modelde hata olduğunu bildirir. */
class ModelStageException(val stage: String, cause: Throwable) :
    Exception("$stage: ${cause.message ?: cause.javaClass.simpleName}", cause)

object AnalysisEngine {

    private suspend inline fun <T> stage(name: String, block: () -> T): T = try {
        block()
    } catch (e: CancellationException) {
        throw e
    } catch (e: ModelStageException) {
        throw e
    } catch (e: Exception) {
        throw ModelStageException(name, e)
    }

    const val MODEL_INPUT = 640

    fun prepare(frame: SourceFrame): PreparedFrame {
        val lb = LetterboxSpec.compute(frame.width, frame.height, MODEL_INPUT)
        return PreparedFrame(frame, lb, BitmapUtils.letterboxPixels(frame.bitmap, lb))
    }

    suspend fun process(
        session: ModeSession,
        frame: SourceFrame,
        clock: () -> Long,
        rangePolicy: DepthRangePolicy? = null
    ): AnalysisResult =
        withContext(Dispatchers.Default) {
            val t0 = clock()
            val prepared = prepare(frame)
            val lb = prepared.letterbox
            val t = when (session) {
                is DetectionSession -> AnalysisSettings.yoloFor(session.spec.profile)
                is SegmentationSession -> AnalysisSettings.yoloFor(session.spec.profile)
                is DepthSession -> AnalysisSettings.yoloFor(session.segSpec.profile)
                else -> AnalysisSettings.yolo
            }
            val thr = InstanceMask.thresholdByte(t.mask)
            fun ms(from: Long) = (clock() - from) / 1e6

            when (session) {
                is DetectionSession -> {
                    val s = clock()
                    val cands = stage("Tespit modeli (${session.spec.assetName})") { session.detect(prepared, t) }
                    val modelMs = ms(s)
                    val profile = session.spec.profile
                    val boxes = cands.map {
                        DetectionBox(it.classId, ClassPalette.label(profile, it.classId), it.score, it.box, ClassPalette.argb(profile, it.classId))
                    }
                    AnalysisResult.Detection(frame, lb, profile, boxes, modelMs, ms(t0))
                }

                is SegmentationSession -> {
                    val s = clock()
                    val instances = stage("Segmentasyon modeli (${session.spec.assetName})") { session.segment(prepared, t) }
                    val modelMs = ms(s)
                    val profile = session.spec.profile
                    val objects = YoloSegProcessor.toSegObjects(profile, instances, t)
                    val overlay = Colormaps.renderClassMasks(
                        lb.contentLeft, lb.contentTop, lb.scaledWidth, lb.scaledHeight,
                        objects.sortedBy { it.instance.score }.map { it.instance.mask to it.argb }, thr
                    )
                    AnalysisResult.Segmentation(frame, lb, profile, objects, overlay, modelMs, ms(t0))
                }

                is DepthSession -> {
                    val (seg, depth) = ParallelRunner.runBoth(
                        clock = clock,
                        dispatcher = Dispatchers.Default,
                        first = { stage("Segmentasyon modeli (${session.segSpec.assetName})") { session.segment(prepared, t) } },
                        second = { stage("Derinlik modeli (${session.depthSpec.assetName})") { session.estimateDepth(prepared) } }
                    )
                    val grid = depth.value
                    val vehicles = seg.value
                        .filter { it.classId == BuiltInProfiles.CAR_CLASS_ID }
                        .map { inst ->
                            VehicleObject(
                                id = inst.id,
                                obj = MaskedObject(inst.id, inst.classId, inst.score, inst.box, inst.mask),
                                contours = MaskContours.trace(inst.mask, thr)
                            )
                        }
                    val parts = seg.value
                        .filter { it.classId != BuiltInProfiles.CAR_CLASS_ID }
                        .map { MaskedObject(it.id, it.classId, it.score, it.box, it.mask) }
                    val raw = DepthScale.robustRange(
                        grid.values, grid.width, lb.contentLeft, lb.contentTop, lb.contentRight, lb.contentBottom
                    )
                    val range = rangePolicy?.next(raw) ?: (raw ?: DepthScale.FIXED_RANGE)
                    val depthMap = Colormaps.renderDepthMap(grid, range)
                    val fill = Colormaps.renderVehicleFill(grid, vehicles.map { it.obj.mask }, thr, range)
                    AnalysisResult.Depth(
                        frame = frame, letterbox = lb, depth = grid, depthMap = depthMap, vehicleFill = fill,
                        vehicles = vehicles, parts = parts,
                        segMillis = seg.millis, depthMillis = depth.millis, totalMillis = ms(t0),
                        range = range
                    )
                }

                else -> throw IllegalStateException("Bilinmeyen oturum türü: ${session.label}")
            }
        }
}
