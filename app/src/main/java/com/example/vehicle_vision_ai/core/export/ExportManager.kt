package com.example.vehicle_vision_ai.core.export

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.provider.DocumentsContract
import android.provider.OpenableColumns
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Kullanıcının sistem dosya oluşturma seçicisiyle seçtiği yerel hedefe doğrudan akışla yazar.
 * Uygulama içinde ikinci bir kopya veya kalıcı geçmiş tutulmaz. Başarısızlıkta yalnızca bu işlem
 * için oluşturulan yarım çıktı silinir; başarı, yazma tamamlandıktan sonra bildirilir.
 */
object ExportManager {

    fun suggestedName(prefix: String, extension: String): String {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        return "${prefix}_$stamp.$extension"
    }

    suspend fun writePng(context: Context, target: Uri, bitmap: Bitmap): Result<String> = withContext(Dispatchers.IO) {
        try {
            val stream = (try { context.contentResolver.openOutputStream(target, "wt") } catch (_: Exception) { null })
                ?: context.contentResolver.openOutputStream(target, "w")
                ?: throw IllegalStateException("Hedef açılamadı")
            stream.use { out ->
                if (!bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)) throw IllegalStateException("PNG kodlanamadı")
                out.flush()
            }
            Result.success(displayName(context, target) ?: "seçilen konum")
        } catch (e: Exception) {
            deleteQuietly(context, target)
            Result.failure(e)
        }
    }

    fun deleteQuietly(context: Context, uri: Uri) {
        try {
            DocumentsContract.deleteDocument(context.contentResolver, uri)
        } catch (_: Exception) {
        }
    }

    fun displayName(context: Context, uri: Uri): String? = try {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }
    } catch (_: Exception) {
        null
    }

    fun friendlyError(e: Throwable): String {
        val msg = e.message.orEmpty()
        return when {
            msg.contains("ENOSPC", ignoreCase = true) || msg.contains("No space", ignoreCase = true) ->
                "Depolama alanı yetersiz; dosya kaydedilmedi."
            else -> "Dosya kaydedilemedi: ${e.message ?: e.javaClass.simpleName}"
        }
    }
}
