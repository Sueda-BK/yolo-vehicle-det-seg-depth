package com.example.vehicle_vision_ai.feature.depth

import android.content.Context
import com.example.vehicle_vision_ai.core.analysis.BaseAnalysisViewModel
import com.example.vehicle_vision_ai.core.history.HistoryRepository
import com.example.vehicle_vision_ai.core.model.AiModule
import com.example.vehicle_vision_ai.core.model.ModelRepository

/**
 * Depth Estimation: her işlenen karede yalnızca segmentasyon ve derinlik birlikte çalışır; araç seçimi çıkarım başlatmaz, hazır sonuç üzerinden ölçer.
 * Ortak oturum, analiz, dışa aktarma ve kayıt mantığı [BaseAnalysisViewModel] içindedir.
 */
class DepthViewModel(
    repository: ModelRepository,
    history: HistoryRepository,
    appContext: Context
) : BaseAnalysisViewModel(AiModule.DEPTH_ESTIMATION, repository, history, appContext)
