package com.example.vehicle_vision_ai.feature.objectdetection

import android.content.Context
import com.example.vehicle_vision_ai.core.analysis.BaseAnalysisViewModel
import com.example.vehicle_vision_ai.core.history.HistoryRepository
import com.example.vehicle_vision_ai.core.model.AiModule
import com.example.vehicle_vision_ai.core.model.ModelRepository

/**
 * Object Detection: yalnızca tespit modeli çalışır.
 * Ortak oturum, analiz, dışa aktarma ve kayıt mantığı [BaseAnalysisViewModel] içindedir.
 */
class ObjectDetectionViewModel(
    repository: ModelRepository,
    history: HistoryRepository,
    appContext: Context
) : BaseAnalysisViewModel(AiModule.OBJECT_DETECTION, repository, history, appContext)
