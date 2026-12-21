package com.example.vehicle_vision_ai.core.history

import com.example.vehicle_vision_ai.core.model.AiModule
import com.example.vehicle_vision_ai.core.model.InputSource
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** Oturum içi analiz özeti. Görüntü, URI, maske, ham derinlik veya ölçüm içermez. */
data class AnalysisHistoryRecord(
    val id: Long,
    val module: AiModule,
    val source: InputSource,
    val summary: String,
    val timestampMs: Long
) {
    fun formattedTimestamp(): String = SimpleDateFormat("HH:mm:ss", Locale.forLanguageTag("tr-TR")).format(Date(timestampMs))
}

/**
 * Geçmiş yalnızca mevcut uygulama oturumunda RAM'de tutulur. analysis_history.json veya
 * seg_history/ oluşturulmaz, eski kayıtlar geri yüklenmez ve önceden kullanıcının kaydettiği
 * dosyalar silinmez. Uygulamadan çıkılınca [clear] çağrılır; süreç sonlanırsa zaten bellekte
 * hiçbir şey kalmaz.
 */
class HistoryRepository private constructor() {

    private val _records = MutableStateFlow<List<AnalysisHistoryRecord>>(emptyList())
    val records: StateFlow<List<AnalysisHistoryRecord>> = _records.asStateFlow()
    private var nextId = 1L

    @Synchronized
    fun addRecord(module: AiModule, source: InputSource, summary: String) {
        val rec = AnalysisHistoryRecord(nextId++, module, source, summary, System.currentTimeMillis())
        _records.value = (listOf(rec) + _records.value).take(MAX_RECORDS)
    }

    @Synchronized
    fun clear() {
        _records.value = emptyList()
    }

    companion object {
        private const val MAX_RECORDS = 50
        val session: HistoryRepository by lazy { HistoryRepository() }
    }
}
