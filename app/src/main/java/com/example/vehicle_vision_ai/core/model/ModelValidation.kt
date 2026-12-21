package com.example.vehicle_vision_ai.core.model

/** Bir TFLite tensörünün şekli ve veri tipi (ör. "FLOAT32"). */
data class TensorSpec(val shape: List<Int>, val dtype: String) {
    constructor(shape: IntArray, dtype: String) : this(shape.toList(), dtype)

    override fun toString(): String = "$dtype${shape}"
}

/** Doğrulanmış ve çözümlenmiş model sözleşmesi: çözümleyiciler yalnızca bunu kullanır. */
data class ResolvedModelSpec(
    val profile: ModelProfile,
    val assetName: String,
    val metadata: ModelMetadata,
    val inputLayout: InputLayout,
    val inputSize: Int,
    // YOLO (DETECT / SEGMENT)
    val end2end: Boolean = false,
    val predsOutputIndex: Int = -1,
    /** true: [1, C, N] (kanal önce), false: [1, N, C]. */
    val predsChannelsFirst: Boolean = true,
    val numCandidates: Int = 0,
    val numChannels: Int = 0,
    val maskCoefficients: Int = 0,
    val protoOutputIndex: Int = -1,
    val protoLayout: InputLayout = InputLayout.NCHW,
    val protoHeight: Int = 0,
    val protoWidth: Int = 0,
    // DEPTH
    val depthOutputIndex: Int = -1,
    val depthHeight: Int = 0,
    val depthWidth: Int = 0,
    /** Derinlik çıkışında y*W+x elemanının tampondaki kaydırması için kanal-son düzen bayrağı. */
    val depthChannelsLast: Boolean = false
) {
    val numClasses: Int get() = profile.numClasses
}

sealed class ValidationResult {
    data class Accepted(val spec: ResolvedModelSpec) : ValidationResult()
    data class Rejected(val reason: String) : ValidationResult()
}

sealed class MetadataCheck {
    data class Ok(val metadata: ModelMetadata) : MetadataCheck()
    data class Failed(val reason: String) : MetadataCheck()
}

/**
 * Model doğrulayıcı. Bilinmeyen veya çelişen modeller açık bir Türkçe gerekçeyle reddedilir.
 * Hiçbir tensör sırası veya şekli varsayılmaz: çıkışlar şekillerine göre tanınır.
 */
object ModelValidator {

    private const val COCO_CLASS_COUNT = 80

    /** Gömülü metadata ile isteğe bağlı yan JSON'u birleştirip profile göre denetler. */
    fun checkMetadata(
        profile: ModelProfile,
        assetName: String,
        embedded: ModelMetadata?,
        sideJson: Map<String, Any?>?
    ): MetadataCheck {
        val side = sideJson?.let { ModelMetadata.fromMap(it) }
        val meta = embedded ?: side
            ?: return MetadataCheck.Failed("$assetName: gömülü metadata.json veya doğrulanmış yan JSON bulunamadı")

        if (embedded != null && side != null) {
            conflict(embedded.task, side.task)?.let { return MetadataCheck.Failed("$assetName: yan JSON görev alanı gömülü metadata ile çelişiyor ($it)") }
            if (side.names != null && embedded.names != null &&
                side.names.map(profile::canonicalClassName) != embedded.names.map(profile::canonicalClassName)
            ) return MetadataCheck.Failed("$assetName: yan JSON sınıf listesi gömülü metadata ile çelişiyor")
            if (side.imgsz != null && embedded.imgsz != null && side.imgsz != embedded.imgsz)
                return MetadataCheck.Failed("$assetName: yan JSON imgsz değeri gömülü metadata ile çelişiyor")
        }

        val task = meta.task ?: return MetadataCheck.Failed("$assetName: metadata görev (task) alanı yok")
        if (task != profile.task.metadataTask) {
            return MetadataCheck.Failed("$assetName: görev '$task', beklenen '${profile.task.metadataTask}'")
        }
        val names = meta.names ?: return MetadataCheck.Failed("$assetName: metadata sınıf listesi (names) yok")
        if (profile.task != ModelTask.DEPTH) {
            if (names.size == COCO_CLASS_COUNT && profile.numClasses != COCO_CLASS_COUNT) {
                return MetadataCheck.Failed(
                    "$assetName: 80 sınıflı COCO örnek modeli; beklenen ${profile.numClasses} sınıf (" +
                        profile.classNames.joinToString(", ") + ")"
                )
            }
            val canon = names.map(profile::canonicalClassName)
            if (canon != profile.classNames) {
                return MetadataCheck.Failed(
                    "$assetName: sınıf sırası uyumsuz ${canon}; beklenen ${profile.classNames}"
                )
            }
        }
        val imgsz = meta.imgsz
        if (imgsz != null && imgsz != listOf(profile.inputSize, profile.inputSize)) {
            return MetadataCheck.Failed("$assetName: giriş boyutu $imgsz, beklenen ${profile.inputSize}×${profile.inputSize}")
        }
        if (meta.channels != null && meta.channels != 3) {
            return MetadataCheck.Failed("$assetName: ${meta.channels} kanallı giriş desteklenmiyor")
        }
        if (meta.batch != null && meta.batch != 1) {
            return MetadataCheck.Failed("$assetName: batch=${meta.batch} desteklenmiyor")
        }
        // Yan JSON'da beyan edilen şekiller tensörlerle sonradan karşılaştırılır (validateTensors).
        return MetadataCheck.Ok(meta)
    }

    /** Metadata'ya bakarak dosyanın hangi profile uyduğunu bulur (yoksa null). */
    fun matchProfile(assetName: String, embedded: ModelMetadata?, sideJson: Map<String, Any?>?): Pair<ModelProfile?, String?> {
        var lastReason: String? = null
        val task = (embedded?.task ?: sideJson?.get("task") as? String)
        val candidates = BuiltInProfiles.all.filter { task == null || it.task.metadataTask == task }
        for (profile in candidates) {
            when (val r = checkMetadata(profile, assetName, embedded, sideJson)) {
                is MetadataCheck.Ok -> return profile to null
                is MetadataCheck.Failed -> lastReason = r.reason
            }
        }
        return null to (lastReason ?: "$assetName: bilinen hiçbir model profiline uymuyor (görev: ${task ?: "?"})")
    }

    fun validateTensors(
        profile: ModelProfile,
        assetName: String,
        metadata: ModelMetadata,
        inputs: List<TensorSpec>,
        outputs: List<TensorSpec>,
        sideJson: Map<String, Any?>? = null
    ): ValidationResult {
        fun reject(msg: String) = ValidationResult.Rejected("$assetName: $msg")

        if (inputs.size != 1) return reject("${inputs.size} giriş tensörü var, 1 bekleniyor")
        val input = inputs[0]
        if (input.dtype != profile.inputDType) return reject("giriş veri tipi ${input.dtype}, beklenen ${profile.inputDType}")
        val s = profile.inputSize
        val layout = when (input.shape) {
            listOf(1, 3, s, s) -> InputLayout.NCHW
            listOf(1, s, s, 3) -> InputLayout.NHWC
            else -> return reject("giriş şekli ${input.shape}, beklenen [1,3,$s,$s] veya [1,$s,$s,3]")
        }
        outputs.forEachIndexed { i, o ->
            if (o.dtype != "FLOAT32") return reject("çıkış $i veri tipi ${o.dtype}, FLOAT32 bekleniyor")
        }
        declaredShapesConflict(sideJson, input, outputs)?.let { return reject(it) }

        return when (profile.task) {
            ModelTask.DEPTH -> validateDepth(profile, assetName, metadata, layout, outputs)
            ModelTask.DETECT -> validateYolo(profile, assetName, metadata, layout, outputs, withMasks = false)
            ModelTask.SEGMENT -> validateYolo(profile, assetName, metadata, layout, outputs, withMasks = true)
        }
    }

    private fun validateDepth(
        profile: ModelProfile, assetName: String, metadata: ModelMetadata,
        layout: InputLayout, outputs: List<TensorSpec>
    ): ValidationResult {
        if (outputs.size != 1) return ValidationResult.Rejected("$assetName: derinlik modelinde ${outputs.size} çıkış var, 1 bekleniyor")
        val sh = outputs[0].shape
        val s = profile.inputSize
        val (h, w, channelsLast) = when {
            sh.size == 4 && sh[0] == 1 && sh[1] == 1 -> Triple(sh[2], sh[3], false)
            sh.size == 4 && sh[0] == 1 && sh[3] == 1 -> Triple(sh[1], sh[2], true)
            sh.size == 3 && sh[0] == 1 -> Triple(sh[1], sh[2], false)
            else -> return ValidationResult.Rejected("$assetName: derinlik çıkış şekli $sh desteklenmiyor")
        }
        if (h != s || w != s) {
            return ValidationResult.Rejected("$assetName: derinlik çıkışı ${h}×$w, beklenen ${s}×$s (giriş ile aynı ızgara)")
        }
        return ValidationResult.Accepted(
            ResolvedModelSpec(
                profile = profile, assetName = assetName, metadata = metadata,
                inputLayout = layout, inputSize = s,
                depthOutputIndex = 0, depthHeight = h, depthWidth = w, depthChannelsLast = channelsLast
            )
        )
    }

    private fun validateYolo(
        profile: ModelProfile, assetName: String, metadata: ModelMetadata,
        layout: InputLayout, outputs: List<TensorSpec>, withMasks: Boolean
    ): ValidationResult {
        fun reject(msg: String) = ValidationResult.Rejected("$assetName: $msg")
        val nc = profile.numClasses
        val preds = outputs.withIndex().filter { it.value.shape.size == 3 }
        val protos = outputs.withIndex().filter { it.value.shape.size == 4 }
        if (preds.size != 1) return reject("tahmin (3B) çıkışı bulunamadı veya birden fazla: ${outputs.map { it.shape }}")
        if (withMasks && protos.size != 1) return reject("segmentasyon prototip (4B) çıkışı bulunamadı: ${outputs.map { it.shape }}")
        if (!withMasks && protos.isNotEmpty()) return reject("tespit modelinde beklenmeyen 4B çıkış: ${protos.map { it.value.shape }}")
        if (outputs.size != (if (withMasks) 2 else 1)) return reject("çıkış sayısı ${outputs.size} beklenmiyor")

        val p = preds[0]
        val sh = p.value.shape
        if (sh[0] != 1) return reject("tahmin batch boyutu ${sh[0]}")

        var nm = 0
        var protoIdx = -1
        var protoLayout = InputLayout.NCHW
        var ph = 0
        var pw = 0
        if (withMasks) {
            val pr = protos[0]
            protoIdx = pr.index
            val ps = pr.value.shape
            if (ps[0] != 1) return reject("prototip batch boyutu ${ps[0]}")
            val expectedNm = profile.maskCoefficients
            when {
                ps[1] == expectedNm && ps[2] != expectedNm -> { protoLayout = InputLayout.NCHW; ph = ps[2]; pw = ps[3] }
                ps[3] == expectedNm && ps[1] != expectedNm -> { protoLayout = InputLayout.NHWC; ph = ps[1]; pw = ps[2] }
                ps[1] == expectedNm && ps[3] == expectedNm -> return reject("prototip düzeni belirsiz: $ps")
                else -> return reject("prototip şekli $ps; $expectedNm katsayı bekleniyor")
            }
            nm = expectedNm
            if (ph <= 0 || pw <= 0 || profile.inputSize % ph != 0 || profile.inputSize % pw != 0) {
                return reject("prototip çözünürlüğü ${ph}×$pw giriş boyutuna bölünmüyor")
            }
        }

        val rawChannels = 4 + nc + nm
        val e2eChannels = 6 + nm
        val declaredE2E = metadata.end2end
        // Ham düzen: [1, 4+nc+nm, N] veya [1, N, 4+nc+nm]. Sınıf sayısı kanal sayısından türetilmez,
        // profil ve metadata'dan gelir; kanal sayısı sadece doğrulanır.
        val rawCF = sh[1] == rawChannels && sh[2] != rawChannels
        val rawCL = sh[2] == rawChannels && sh[1] != rawChannels
        val e2eRows = sh[2] == e2eChannels

        val end2end: Boolean
        val channelsFirst: Boolean
        val numCandidates: Int
        val numChannels: Int
        when {
            declaredE2E == true -> {
                if (!e2eRows) return reject("end2end=true fakat çıkış $sh; [1,K,$e2eChannels] bekleniyor")
                end2end = true; channelsFirst = false; numCandidates = sh[1]; numChannels = e2eChannels
            }
            rawCF && declaredE2E != true -> {
                end2end = false; channelsFirst = true; numCandidates = sh[2]; numChannels = rawChannels
            }
            rawCL && declaredE2E != true -> {
                end2end = false; channelsFirst = false; numCandidates = sh[1]; numChannels = rawChannels
            }
            declaredE2E == null && e2eRows -> {
                end2end = true; channelsFirst = false; numCandidates = sh[1]; numChannels = e2eChannels
            }
            else -> return reject(
                "tahmin çıkışı $sh profil ile uyumsuz: ham düzende ${rawChannels} kanal (4 kutu + $nc sınıf" +
                    (if (withMasks) " + $nm katsayı" else "") + ") bekleniyor"
            )
        }
        if (numCandidates <= 0) return reject("aday sayısı 0")

        return ValidationResult.Accepted(
            ResolvedModelSpec(
                profile = profile, assetName = assetName, metadata = metadata,
                inputLayout = layout, inputSize = profile.inputSize,
                end2end = end2end, predsOutputIndex = p.index, predsChannelsFirst = channelsFirst,
                numCandidates = numCandidates, numChannels = numChannels,
                maskCoefficients = nm, protoOutputIndex = protoIdx, protoLayout = protoLayout,
                protoHeight = ph, protoWidth = pw
            )
        )
    }

    /** Yan JSON'da input_shape / output_shapes beyan edildiyse tensörlerle birebir eşleşmeli. */
    private fun declaredShapesConflict(side: Map<String, Any?>?, input: TensorSpec, outputs: List<TensorSpec>): String? {
        if (side == null) return null
        (side["input_shape"] as? List<*>)?.let { decl ->
            val d = decl.map { (it as? Number)?.toInt() }
            if (d != input.shape) return "yan JSON giriş şekli $d, tensör ${input.shape}"
        }
        (side["output_shapes"] as? List<*>)?.let { decl ->
            val d = decl.map { o -> (o as? List<*>)?.map { (it as? Number)?.toInt() } }
            val actual = outputs.map { it.shape }
            if (d.sortedBy { it.toString() } != actual.sortedBy { it.toString() }) return "yan JSON çıkış şekilleri $d, tensörler $actual"
        }
        return null
    }

    private fun conflict(a: String?, b: String?): String? = if (a != null && b != null && a != b) "$a ≠ $b" else null
}
