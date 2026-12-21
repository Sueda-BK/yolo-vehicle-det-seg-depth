package com.example.vehicle_vision_ai.core.model

import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Tek bir LiteRT Interpreter'ı ve ona ait giriş/çıkış tamponlarını sahiplenir. Tamponlar başka
 * bir çalıştırıcıyla paylaşılmaz; erişim [com.example.vehicle_vision_ai.core.session.GuardedRunner]
 * kilidi altında yapılır. İlk sürüm CPU üzerinde çalışır (GPU zorunlu değil); başlangıçta model
 * başına 2 iş parçacığı kullanılır.
 */
class LiteRtRunner(
    /** Bellek eşlemeli model; Interpreter yaşadıkça referans tutulmalı. */
    private val modelBuffer: ByteBuffer,
    threads: Int = DEFAULT_THREADS
) : AutoCloseable {

    private val interpreter: Interpreter = Interpreter(
        modelBuffer,
        Interpreter.Options().apply { setNumThreads(threads) }
    )

    private var input: ByteBuffer? = null
    private var outputs: Array<ByteBuffer> = emptyArray()
    private var scratch: Array<FloatArray> = emptyArray()
    private var outputMap: Map<Int, Any> = emptyMap()

    fun inputSpecs(): List<TensorSpec> = (0 until interpreter.inputTensorCount).map {
        val t = interpreter.getInputTensor(it)
        TensorSpec(t.shape(), t.dataType().name)
    }

    fun outputSpecs(): List<TensorSpec> = (0 until interpreter.outputTensorCount).map {
        val t = interpreter.getOutputTensor(it)
        TensorSpec(t.shape(), t.dataType().name)
    }

    /** Doğrulamadan sonra tamponları bir kez ayırır (her karede model yüklenmez veya ayrılmaz). */
    fun allocateBuffers() {
        val inBytes = interpreter.getInputTensor(0).numBytes()
        input = ByteBuffer.allocateDirect(inBytes).order(ByteOrder.nativeOrder())
        outputs = Array(interpreter.outputTensorCount) { i ->
            ByteBuffer.allocateDirect(interpreter.getOutputTensor(i).numBytes()).order(ByteOrder.nativeOrder())
        }
        scratch = Array(outputs.size) { i -> FloatArray(interpreter.getOutputTensor(i).numElements()) }
        outputMap = outputs.indices.associateWith { outputs[it] as Any }
    }

    /** Kilit altında çağrılmalı. */
    fun inputBuffer(): ByteBuffer = checkNotNull(input) { "Tamponlar ayrılmadı" }.also { it.rewind() }

    /** Kilit altında çağrılmalı: girişin doldurulmuş olması gerekir. */
    fun run() {
        val inBuf = checkNotNull(input).also { it.rewind() }
        for (o in outputs) o.rewind()
        interpreter.runForMultipleInputsOutputs(arrayOf<Any>(inBuf), outputMap)
    }

    /**
     * Çıkışı çalıştırıcıya ait geçici diziye kopyalar ve onu döndürür. Dönen dizi yalnızca kilit
     * altında geçerlidir; yayınlanacak veriler kopyalanmalıdır.
     */
    fun readOutput(index: Int): FloatArray {
        val buf = outputs[index]
        buf.rewind()
        buf.asFloatBuffer().get(scratch[index])
        return scratch[index]
    }

    /** Çıkışı yeni bir diziye kopyalar (yayınlanacak ham derinlik gibi). */
    fun copyOutput(index: Int): FloatArray {
        val buf = outputs[index]
        buf.rewind()
        val out = FloatArray(scratch[index].size)
        buf.asFloatBuffer().get(out)
        return out
    }

    override fun close() {
        interpreter.close()
        input = null
        outputs = emptyArray()
        scratch = emptyArray()
        outputMap = emptyMap()
    }

    companion object {
        const val DEFAULT_THREADS = 2
    }
}
