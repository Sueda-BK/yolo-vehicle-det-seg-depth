package com.example

import android.graphics.Color
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.example.vehicle_vision_ai.core.history.HistoryRepository
import com.example.vehicle_vision_ai.core.model.ModelRepository
import com.example.vehicle_vision_ai.ui.navigation.VehicleVisionNavGraph
import com.example.vehicle_vision_ai.ui.theme.VehicleVisionTheme

class MainActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(Color.parseColor("#1E293B")),
            navigationBarStyle = SystemBarStyle.dark(Color.parseColor("#0F172A"))
        )

        val modelRepository = ModelRepository.get(applicationContext)
        val historyRepository = HistoryRepository.session

        setContent {
            VehicleVisionTheme {
                VehicleVisionNavGraph(
                    modelRepository = modelRepository,
                    historyRepository = historyRepository
                )
            }
        }
    }

    override fun onDestroy() {
        // Uygulamadan gerçek çıkışta (ekran dönüşü değil) oturum verileri sıfırlanır. Kamera,
        // çıkarım ve kayıt kaynakları her ekranın ViewModel'i temizlenirken bırakılır.
        // Süreç sonlandırılırsa bu kod çalışmayabilir; kalıcı durum zaten tutulmadığından
        // sonraki açılış yine boş başlar.
        if (isFinishing) HistoryRepository.session.clear()
        super.onDestroy()
    }
}
