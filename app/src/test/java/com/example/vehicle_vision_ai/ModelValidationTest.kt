package com.example.vehicle_vision_ai

import com.example.vehicle_vision_ai.core.json.MiniJson
import com.example.vehicle_vision_ai.core.model.BuiltInProfiles
import com.example.vehicle_vision_ai.core.model.InputLayout
import com.example.vehicle_vision_ai.core.model.MetadataCheck
import com.example.vehicle_vision_ai.core.model.ModelMetadata
import com.example.vehicle_vision_ai.core.model.ModelValidator
import com.example.vehicle_vision_ai.core.model.TensorSpec
import com.example.vehicle_vision_ai.core.model.TfliteMetadata
import com.example.vehicle_vision_ai.core.model.ValidationResult
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class ModelValidationTest {

    // Dosyalara gömülü gerçek metadata (export bilgileri) — uygulamaya eklenen modellerden alındı.
    private val segMeta = """{"description": "Ultralytics YOLO26m-seg model trained on /content/yolo_3class_combined/data.yaml", "author": "Ultralytics", "version": "8.4.246", "stride": 32, "task": "segment", "head": "Segment26", "batch": 1, "imgsz": [640, 640], "names": {"0": "car", "1": "wheel", "2": "front_windscreen"}, "channels": 3, "end2end": false}"""
    private val detMeta = """{"description": "Ultralytics last model", "stride": 32, "task": "detect", "head": "Detect", "batch": 1, "imgsz": [640, 640], "names": {"0": "car", "1": "headlamp", "2": "wheel_front_low", "3": "door", "4": "front_windsceen", "5": "hood", "6": "rear_lamp", "7": "rear_winsceen", "8": "side_mirror", "9": "side_window", "10": "tailgate", "11": "wheel", "12": "sunroof"}, "channels": 3, "end2end": false}"""
    private val depthMeta = """{"description": "Ultralytics YOLO26m-depth-log model", "stride": 32, "task": "depth", "head": "Depth", "batch": 1, "imgsz": [640, 640], "names": {"0": "depth"}, "channels": 3, "end2end": false}"""
    private val cocoNames = (0 until 80).joinToString(",") { "\"$it\": \"c$it\"" }.replace("\"c2\"", "\"car\"")
    private val oldCocoSegMeta = """{"description": "Ultralytics YOLOv8n-seg model trained on coco.yaml", "task": "segment", "batch": 1, "imgsz": [640, 640], "names": {$cocoNames}, "channels": 3, "end2end": false}"""

    private val input = listOf(TensorSpec(listOf(1, 3, 640, 640), "FLOAT32"))

    @Test
    fun threeClassSegmentationProfileAcceptsRealExport() {
        val meta = ModelMetadata.fromJson(segMeta)
        val check = ModelValidator.checkMetadata(BuiltInProfiles.CAR_SEGMENTATION_3, "car_parts_yolo26_seg.tflite", meta, null)
        assertTrue(check is MetadataCheck.Ok)
        val r = ModelValidator.validateTensors(
            BuiltInProfiles.CAR_SEGMENTATION_3, "car_parts_yolo26_seg.tflite", meta, input,
            listOf(TensorSpec(listOf(1, 39, 8400), "FLOAT32"), TensorSpec(listOf(1, 32, 160, 160), "FLOAT32"))
        )
        val spec = (r as ValidationResult.Accepted).spec
        assertEquals(0, spec.predsOutputIndex)
        assertEquals(1, spec.protoOutputIndex)
        assertTrue(spec.predsChannelsFirst)
        assertEquals(8400, spec.numCandidates)
        assertEquals(39, spec.numChannels)
        assertEquals(32, spec.maskCoefficients)
        assertEquals(InputLayout.NCHW, spec.protoLayout)
        assertEquals(160, spec.protoHeight)
        assertEquals("car", spec.profile.classNames[BuiltInProfiles.CAR_CLASS_ID])
        assertEquals(listOf("car", "wheel", "front_windscreen"), spec.profile.classNames)
    }

    @Test
    fun tensorOrderIsNotAssumed() {
        val meta = ModelMetadata.fromJson(segMeta)
        val r = ModelValidator.validateTensors(
            BuiltInProfiles.CAR_SEGMENTATION_3, "x.tflite", meta, input,
            listOf(TensorSpec(listOf(1, 160, 160, 32), "FLOAT32"), TensorSpec(listOf(1, 8400, 39), "FLOAT32"))
        )
        val spec = (r as ValidationResult.Accepted).spec
        assertEquals(1, spec.predsOutputIndex)
        assertEquals(0, spec.protoOutputIndex)
        assertFalse(spec.predsChannelsFirst)
        assertEquals(InputLayout.NHWC, spec.protoLayout)
    }

    @Test
    fun end2endFinalOutputReadsSchemaWithoutDerivingClassCount() {
        val meta = ModelMetadata.fromJson(segMeta.replace("\"end2end\": false", "\"end2end\": true"))
        val r = ModelValidator.validateTensors(
            BuiltInProfiles.CAR_SEGMENTATION_3, "e2e.tflite", meta, input,
            listOf(TensorSpec(listOf(1, 300, 38), "FLOAT32"), TensorSpec(listOf(1, 32, 160, 160), "FLOAT32"))
        )
        val spec = (r as ValidationResult.Accepted).spec
        assertTrue(spec.end2end)
        assertEquals(300, spec.numCandidates)
        assertEquals(3, spec.numClasses) // profilden, 38'den türetilmedi
    }

    @Test
    fun oldCocoSampleWithSameNameIsRejected() {
        val meta = ModelMetadata.fromJson(oldCocoSegMeta)
        val check = ModelValidator.checkMetadata(BuiltInProfiles.CAR_SEGMENTATION_3, "car_parts_yolo26_seg.tflite", meta, null)
        assertTrue(check is MetadataCheck.Failed)
        assertTrue((check as MetadataCheck.Failed).reason.contains("COCO"))
        val (profile, reason) = ModelValidator.matchProfile("car_parts_yolo26_seg.tflite", meta, null)
        assertNull(profile)
        assertNotNull(reason)
    }

    @Test
    fun wrongModelInSegmentationSlotIsRejected() {
        val meta = ModelMetadata.fromJson(detMeta)
        val check = ModelValidator.checkMetadata(BuiltInProfiles.CAR_SEGMENTATION_3, "car_parts_yolo26_seg.tflite", meta, null)
        assertTrue(check is MetadataCheck.Failed)
    }

    @Test
    fun detectionProfileAcceptsExportTyposViaAliasesAndKeepsItsOwnCatalog() {
        val meta = ModelMetadata.fromJson(detMeta)
        val (profile, _) = ModelValidator.matchProfile("vehicle_detection.tflite", meta, null)
        assertEquals(BuiltInProfiles.VEHICLE_PARTS_DETECTION, profile)
        assertEquals(13, profile!!.numClasses)
        val r = ModelValidator.validateTensors(profile, "vehicle_detection.tflite", meta, input, listOf(TensorSpec(listOf(1, 17, 8400), "FLOAT32")))
        assertTrue(r is ValidationResult.Accepted)
        // Segmentasyon kataloğu tespit kataloğunu ezmez
        assertEquals(3, BuiltInProfiles.CAR_SEGMENTATION_3.numClasses)
    }

    @Test
    fun corruptOrMismatchedTensorsAreRejected() {
        val meta = ModelMetadata.fromJson(segMeta)
        val p = BuiltInProfiles.CAR_SEGMENTATION_3
        fun rej(inputs: List<TensorSpec>, outs: List<TensorSpec>) =
            ModelValidator.validateTensors(p, "x", meta, inputs, outs) is ValidationResult.Rejected
        val proto = TensorSpec(listOf(1, 32, 160, 160), "FLOAT32")
        assertTrue(rej(input, listOf(TensorSpec(listOf(1, 116, 8400), "FLOAT32"), proto)))          // 80 sınıf
        assertTrue(rej(input, listOf(TensorSpec(listOf(1, 49, 8400), "FLOAT32"), proto)))           // 13 sınıf
        assertTrue(rej(input, listOf(TensorSpec(listOf(1, 39, 8400), "FLOAT32"))))                  // proto yok
        assertTrue(rej(input, listOf(TensorSpec(listOf(1, 39, 8400), "INT8"), proto)))              // tip
        assertTrue(rej(listOf(TensorSpec(listOf(1, 3, 512, 512), "FLOAT32")), listOf(TensorSpec(listOf(1, 39, 8400), "FLOAT32"), proto)))
        assertTrue(rej(listOf(TensorSpec(listOf(1, 3, 640, 640), "UINT8")), listOf(TensorSpec(listOf(1, 39, 8400), "FLOAT32"), proto)))
        assertTrue(rej(input, listOf(TensorSpec(listOf(1, 39, 8400), "FLOAT32"), TensorSpec(listOf(1, 16, 160, 160), "FLOAT32"))))
    }

    @Test
    fun depthProfileRequiresSameGridAndMetadata() {
        val meta = ModelMetadata.fromJson(depthMeta)
        val p = BuiltInProfiles.METRIC_DEPTH
        assertTrue(ModelValidator.checkMetadata(p, "d.tflite", meta, null) is MetadataCheck.Ok)
        val ok = ModelValidator.validateTensors(p, "d.tflite", meta, input, listOf(TensorSpec(listOf(1, 1, 640, 640), "FLOAT32")))
        assertEquals(640, (ok as ValidationResult.Accepted).spec.depthWidth)
        val bad = ModelValidator.validateTensors(p, "d.tflite", meta, input, listOf(TensorSpec(listOf(1, 1, 320, 320), "FLOAT32")))
        assertTrue(bad is ValidationResult.Rejected)
        assertTrue(ModelValidator.checkMetadata(p, "d.tflite", ModelMetadata.fromJson(segMeta), null) is MetadataCheck.Failed)
    }

    @Test
    fun missingMetadataAndConflictingSideJsonAreRejected() {
        val p = BuiltInProfiles.METRIC_DEPTH
        assertTrue(ModelValidator.checkMetadata(p, "d.tflite", null, null) is MetadataCheck.Failed)
        val side = MiniJson.parseObject("""{"task":"segment","names":["depth"],"imgsz":[640,640]}""")
        assertTrue(ModelValidator.checkMetadata(p, "d.tflite", ModelMetadata.fromJson(depthMeta), side) is MetadataCheck.Failed)
        val sideOk = MiniJson.parseObject("""{"task":"depth","imgsz":640,"input_shape":[1,3,640,640],"output_shapes":[[1,1,640,640]]}""")
        assertTrue(ModelValidator.checkMetadata(p, "d.tflite", ModelMetadata.fromJson(depthMeta), sideOk) is MetadataCheck.Ok)
        val conflictShapes = MiniJson.parseObject("""{"task":"depth","output_shapes":[[1,1,512,512]]}""")
        assertTrue(
            ModelValidator.validateTensors(p, "d", ModelMetadata.fromJson(depthMeta), input,
                listOf(TensorSpec(listOf(1, 1, 640, 640), "FLOAT32")), conflictShapes) is ValidationResult.Rejected
        )
    }

    @Test
    fun embeddedZipMetadataIsReadFromTail() {
        for (method in listOf(ZipEntry.STORED, ZipEntry.DEFLATED)) {
            val prefix = ByteArray(5000) { (it * 31).toByte() }
            val zipBytes = ByteArrayOutputStream().also { bos ->
                ZipOutputStream(bos).use { z ->
                    val data = segMeta.toByteArray()
                    val e = ZipEntry("metadata.json")
                    if (method == ZipEntry.STORED) {
                        e.method = ZipEntry.STORED; e.size = data.size.toLong(); e.compressedSize = data.size.toLong()
                        e.crc = java.util.zip.CRC32().also { it.update(data) }.value
                    }
                    z.putNextEntry(e); z.write(data); z.closeEntry()
                }
            }.toByteArray()
            val all = prefix + zipBytes
            val meta = TfliteMetadata.readMetadata(ByteBuffer.wrap(all))
            assertEquals("segment", meta?.task)
            assertEquals(listOf("car", "wheel", "front_windscreen"), meta?.names)
        }
        assertNull(TfliteMetadata.readMetadata(ByteBuffer.wrap(ByteArray(1000))))
    }

    /** Uygulama assets'indeki gerçek modeller (varsa) doğru profile eşleşmeli. */
    @Test
    fun realAssetsMatchTheirProfiles() {
        val dir = listOf(File("src/main/assets/models"), File("app/src/main/assets/models")).firstOrNull { it.isDirectory }
        assumeTrue(dir != null)
        val expected = mapOf(
            "vehicle_detection.tflite" to BuiltInProfiles.VEHICLE_PARTS_DETECTION,
            "car_parts_yolo26_seg.tflite" to BuiltInProfiles.CAR_SEGMENTATION_3,
            "yolo26m_depth_best_640_fp32.tflite" to BuiltInProfiles.METRIC_DEPTH
        )
        for ((name, profile) in expected) {
            val f = File(dir, name)
            if (!f.isFile) continue
            RandomAccessFile(f, "r").use { raf ->
                val buf = raf.channel.map(FileChannel.MapMode.READ_ONLY, 0, raf.length())
                val meta = TfliteMetadata.readMetadata(buf)
                val (matched, reason) = ModelValidator.matchProfile(name, meta, null)
                assertEquals("$name: $reason", profile, matched)
            }
        }
    }
}
