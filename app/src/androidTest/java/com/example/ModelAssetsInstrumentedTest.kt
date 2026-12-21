package com.example

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.vehicle_vision_ai.core.analysis.AnalysisEngine
import com.example.vehicle_vision_ai.core.analysis.AnalysisResult
import com.example.vehicle_vision_ai.core.analysis.SourceFrame
import com.example.vehicle_vision_ai.core.geometry.UprightTransform
import com.example.vehicle_vision_ai.core.model.AiModule
import com.example.vehicle_vision_ai.core.model.ModelRepository
import com.example.vehicle_vision_ai.core.pipeline.FrameMeta
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * Emülatörde (CPU, çevrimdışı) gerçek modellerle: her mod oturumu açılır, tensörler profile göre
 * doğrulanır ve sentetik bir kare uçtan uca işlenir. Uygulama klasörlerinde analiz dosyası
 * oluşmadığı da denetlenir.
 */
@RunWith(AndroidJUnit4::class)
class ModelAssetsInstrumentedTest {

    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test
    fun everyModeOpensWithValidatedModelsAndProcessesAFrame() = runBlocking {
        val repo = ModelRepository.get(context)
        for (module in AiModule.entries) {
            val session = repo.openSession(module)
            try {
                val bmp = android.graphics.Bitmap.createBitmap(1280, 720, android.graphics.Bitmap.Config.ARGB_8888)
                bmp.eraseColor(0xFF808080.toInt())
                val frame = SourceFrame(
                    bmp,
                    FrameMeta(1, session.sessionId, 0, 1280, 720, System.nanoTime(), UprightTransform.identity(1280, 720))
                )
                val result = AnalysisEngine.process(session, frame, { System.nanoTime() })
                assertEquals(module, result.module)
                if (result is AnalysisResult.Depth) {
                    assertEquals(640 * 640, result.depth.values.size)
                    assertEquals(640, result.letterbox.scaledWidth)
                    assertEquals(360, result.letterbox.scaledHeight)
                }
            } finally {
                session.close()
            }
        }
    }

    @Test
    fun noAnalysisFilesAreCreatedInAppFolders() {
        val forbidden = listOf("analysis_history.json", "seg_history")
        val dirs = listOfNotNull(context.filesDir, context.cacheDir, context.getExternalFilesDir(null))
        for (d in dirs) {
            val names = d.walkTopDown().map(File::getName).toSet()
            forbidden.forEach { assertTrue("$it bulunmamalı: ${d.path}", it !in names) }
        }
    }
}
