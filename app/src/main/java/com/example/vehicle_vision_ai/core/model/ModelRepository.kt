package com.example.vehicle_vision_ai.core.model

import android.content.Context
import com.example.vehicle_vision_ai.core.json.MiniJson
import com.example.vehicle_vision_ai.core.session.GuardedRunner
import com.example.vehicle_vision_ai.core.session.ModeSession
import com.example.vehicle_vision_ai.core.session.SessionLifecycle
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.security.MessageDigest

/** assets/models/ altındaki bir dosyanın metadata düzeyindeki durumu. */
data class AssetEntry(
    val assetName: String,
    val sizeBytes: Long,
    val metadata: ModelMetadata?,
    val profile: ModelProfile?,
    val rejection: String?
)

/** Bir modun hazır olma durumu. Hazır değilse eksik/uyumsuz dosya adları açıkça yazılır. */
data class ModeReadiness(
    val module: AiModule,
    val ready: Boolean,
    val message: String,
    /** Görev → uyumlu dosyalar (birden fazlaysa kullanıcı seçer). */
    val compatible: Map<ModelTask, List<String>>,
    val selected: Map<ModelTask, String>
)

data class ModelCatalog(
    val scanned: Boolean = false,
    val entries: List<AssetEntry> = emptyList(),
    val readiness: Map<AiModule, ModeReadiness> = emptyMap()
) {
    fun readinessFor(module: AiModule): ModeReadiness? = readiness[module]
}

class ModelUnavailableException(message: String) : Exception(message)

/**
 * Model kataloğu ve mod oturumu fabrikası. Artık tek bir global "aktif Interpreter" yoktur:
 * her ekran (ViewModel) kendi mod oturumunu açar ve kapatır; başka bir ekran onu kapatamaz.
 * Oturum açma kısa bir yaşam döngüsü kilidiyle sıraya konur, çıkarım bu kilit altında yapılmaz.
 */
class ModelRepository private constructor(private val appContext: Context) {

    /** Oturum kapatma gibi işler için ana iş parçacığını bloke etmeyen uygulama kapsamı. */
    val appScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    private val lifecycle = SessionLifecycle()
    private val verifiedHashes = HashMap<String, Boolean>()

    private val _catalog = MutableStateFlow(ModelCatalog())
    val catalog: StateFlow<ModelCatalog> = _catalog.asStateFlow()

    /** Bellekte tutulan açık profil seçimi (görev → dosya). */
    private val userSelection = HashMap<ModelTask, String>()

    fun refresh() {
        appScope.launch(Dispatchers.IO) { _catalog.value = scan() }
    }

    fun selectAsset(task: ModelTask, assetName: String) {
        synchronized(userSelection) { userSelection[task] = assetName }
        val current = _catalog.value
        if (current.scanned) _catalog.value = current.copy(readiness = computeReadiness(current.entries))
    }

    private fun scan(): ModelCatalog {
        val names = try {
            appContext.assets.list(MODELS_DIR)?.filter { it.endsWith(".tflite") }?.sorted().orEmpty()
        } catch (_: Exception) {
            emptyList()
        }
        val entries = names.map { inspect(it) }
        return ModelCatalog(scanned = true, entries = entries, readiness = computeReadiness(entries))
    }

    private fun inspect(name: String): AssetEntry {
        val path = "$MODELS_DIR/$name"
        return try {
            val (buffer, size) = mapAsset(path)
            val embedded = TfliteMetadata.readMetadata(buffer)
            val side = readSideJson(name)
            val (profile, reason) = ModelValidator.matchProfile(name, embedded, side)
            AssetEntry(name, size, embedded, profile, reason)
        } catch (e: Exception) {
            AssetEntry(name, -1, null, null, "$name: okunamadı (${e.message ?: e.javaClass.simpleName})")
        }
    }

    /** İsteğe bağlı doğrulanmış yan JSON: <ad>.json veya derinlik için depth_model_info.json. */
    private fun readSideJson(modelName: String): Map<String, Any?>? {
        val base = modelName.removeSuffix(".tflite")
        val candidates = listOf("$MODELS_DIR/$base.json", "$MODELS_DIR/${base}_info.json") +
            if (base.contains("depth")) listOf("$MODELS_DIR/depth_model_info.json") else emptyList()
        for (c in candidates) {
            val text = try {
                appContext.assets.open(c).use { it.readBytes().toString(Charsets.UTF_8) }
            } catch (_: Exception) {
                continue
            }
            return try { MiniJson.parseObject(text) } catch (_: Exception) { mapOf("task" to "__invalid_side_json__") }
        }
        return null
    }

    private fun computeReadiness(entries: List<AssetEntry>): Map<AiModule, ModeReadiness> {
        val byTask = ModelTask.entries.associateWith { task -> entries.filter { it.profile?.task == task }.map { it.assetName } }
        val selected = HashMap<ModelTask, String>()
        for ((task, files) in byTask) {
            if (files.isEmpty()) continue
            val user = synchronized(userSelection) { userSelection[task] }
            val default = BuiltInProfiles.forTask(task).map { it.defaultAssetName }.firstOrNull { it in files }
            selected[task] = user?.takeIf { it in files } ?: default ?: files.first()
        }
        return AiModule.entries.associateWith { module ->
            val missing = module.requiredTasks.filter { byTask[it].isNullOrEmpty() }
            val message = if (missing.isEmpty()) {
                "Hazır • " + module.requiredTasks.joinToString(" + ") { selected[it] ?: "" }
            } else missing.joinToString("\n") { task -> missingMessage(task, entries) }
            ModeReadiness(
                module = module,
                ready = missing.isEmpty(),
                message = message,
                compatible = module.requiredTasks.associateWith { byTask[it].orEmpty() },
                selected = selected.filterKeys { it in module.requiredTasks }
            )
        }
    }

    private fun missingMessage(task: ModelTask, entries: List<AssetEntry>): String {
        val profile = BuiltInProfiles.forTask(task).first()
        val expected = "assets/$MODELS_DIR/${profile.defaultAssetName}"
        val rejected = entries.firstOrNull { it.assetName == profile.defaultAssetName && it.profile == null }
        val head = when (task) {
            ModelTask.SEGMENT -> "Üç sınıflı segmentasyon modeli bekleniyor"
            ModelTask.DEPTH -> "Derinlik modeli bekleniyor"
            ModelTask.DETECT -> "Tespit modeli yok, Object Detection devre dışı"
        }
        return if (rejected != null) "$head • ${rejected.rejection}" else "$head • eksik dosya: $expected"
    }

    // ---------------------------------------------------------------- oturumlar

    suspend fun openSession(module: AiModule): ModeSession = withContext(Dispatchers.IO) {
        val cat = _catalog.value.takeIf { it.scanned } ?: scan().also { _catalog.value = it }
        val readiness = cat.readinessFor(module) ?: throw ModelUnavailableException("Model kataloğu okunamadı")
        if (!readiness.ready) throw ModelUnavailableException(readiness.message)

        // Tek modelli modlarda çekirdeklerin çoğu tek modele; Depth'te iki model paylaşır.
        val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val threads = if (module == AiModule.DEPTH_ESTIMATION) (cores / 2).coerceIn(1, 4) else cores.coerceIn(1, 4)

        lifecycle.open { track ->
            fun load(task: ModelTask): Pair<GuardedRunner<LiteRtRunner>, ResolvedModelSpec> {
                val asset = readiness.selected[task] ?: throw ModelUnavailableException("$task için model seçilmedi")
                val entry = cat.entries.first { it.assetName == asset }
                val profile = entry.profile ?: throw ModelUnavailableException(entry.rejection ?: "$asset uyumsuz")
                val (buffer, size) = mapAsset("$MODELS_DIR/$asset")
                verifyKnownAsset(profile, asset, size, buffer)
                val runner = LiteRtRunner(buffer, threads)
                track(runner)
                val meta = entry.metadata ?: throw ModelUnavailableException("$asset: metadata yok")
                val result = ModelValidator.validateTensors(
                    profile, asset, meta, runner.inputSpecs(), runner.outputSpecs(), readSideJson(asset)
                )
                val spec = when (result) {
                    is ValidationResult.Accepted -> result.spec
                    is ValidationResult.Rejected -> throw ModelUnavailableException(result.reason)
                }
                runner.allocateBuffers()
                return GuardedRunner(asset, runner) to spec
            }

            val id = lifecycle.nextSessionId()
            when (module) {
                AiModule.OBJECT_DETECTION -> {
                    val (r, s) = load(ModelTask.DETECT)
                    DetectionSession(id, r, s)
                }
                AiModule.SEGMENTATION -> {
                    val (r, s) = load(ModelTask.SEGMENT)
                    SegmentationSession(id, r, s)
                }
                AiModule.DEPTH_ESTIMATION -> {
                    val (sr, ss) = load(ModelTask.SEGMENT)
                    val (dr, ds) = load(ModelTask.DEPTH)
                    DepthSession(id, sr, ss, dr, ds)
                }
            }
        }
    }

    /** Oturumu ana iş parçacığını bloke etmeden ve ViewModel iptalinden etkilenmeden kapatır. */
    fun closeSessionAsync(session: ModeSession?) {
        if (session == null) return
        appScope.launch(NonCancellable) { session.close() }
    }

    private fun verifyKnownAsset(profile: ModelProfile, asset: String, size: Long, buffer: ByteBuffer) {
        val known = profile.knownAssetFor(asset) ?: return
        if (size != known.sizeBytes) {
            throw ModelUnavailableException("$asset: boyut $size bayt, beklenen ${known.sizeBytes} bayt")
        }
        val ok = synchronized(verifiedHashes) { verifiedHashes[asset] } ?: run {
            val md = MessageDigest.getInstance("SHA-256")
            md.update(buffer.duplicate())
            val hex = md.digest().joinToString("") { "%02x".format(it) }
            (hex == known.sha256).also { synchronized(verifiedHashes) { verifiedHashes[asset] = it } }
        }
        if (!ok) throw ModelUnavailableException("$asset: SHA-256 doğrulanamadı")
    }

    /** Asset'i belleğe eşler (noCompress tflite gerekli). Tamamı RAM'e kopyalanmaz. */
    private fun mapAsset(path: String): Pair<MappedByteBuffer, Long> {
        val afd = appContext.assets.openFd(path)
        try {
            val fis = FileInputStream(afd.fileDescriptor)
            try {
                val mapped = fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                return mapped to afd.declaredLength
            } finally {
                fis.close()
            }
        } finally {
            afd.close()
        }
    }

    companion object {
        const val MODELS_DIR = "models"

        @Volatile
        private var instance: ModelRepository? = null

        fun get(context: Context): ModelRepository =
            instance ?: synchronized(this) {
                instance ?: ModelRepository(context.applicationContext).also { instance = it }
            }
    }
}
