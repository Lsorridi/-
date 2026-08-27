package com.newsrec.edge

import android.content.Context
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.nnapi.NnApiDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.min

/**
 * 推荐推理引擎 — 端侧 TFLite 推理核心
 *
 * 职责:
 *   1. 加载 .tflite 模型文件
 *   2. 构建输入张量（用户特征 + 物品特征）
 *   3. 执行推理 (tflite.run)
 *   4. 后处理: 排序取 Top-K
 *   5. 支持 NNAPI/GPU 硬件加速 Delegate
 *
 * 面试考点:
 *   Q: TFLite Interpreter 的工作原理？
 *   A: Interpreter 加载 FlatBuffer 格式的 .tflite 模型，
 *      将其解析为内存中的计算图，然后通过 run() 方法执行前向推理。
 *      每个输入张量需要通过 set_tensor() 填充数据，
 *      invoke() 后通过 get_tensor() 读取输出。
 *
 *   Q: NNAPI Delegate 的作用？
 *   A: Android Neural Networks API (NNAPI) 是 Android 8.1+ 提供的硬件抽象层，
 *      可以将推理操作分发给设备上的 NPU/DSP/GPU 等加速硬件。
 *      在 OPPO/vivo 等手机上，NNAPI 可以调用高通骁龙 NPU 或联发科 APU，
 *      推理速度通常提升 2-5 倍。
 *
 *   Q: 为什么端侧推理要用 batch=1？
 *   A: 端侧是单用户场景，每次只为一个用户做推荐。batch=1 时内存占用最小，
 *      且可以利用 CPU 缓存局部性。如果要为所有物品打分，采用循环推理而非大 batch。
 */
class RecommendationEngine(private val context: Context) {

    companion object {
        private const val TAG = "RecommendationEngine"

        // 模型文件名 (放在 assets/ 目录)
        private const val MODEL_FILENAME = "model_int8.tflite"

        // 物品数和类别数 (与训练配置一致)
        const val N_ITEMS = 500
        const val N_CATEGORIES = 12

        // 类别名称
        val CATEGORY_NAMES = arrayOf(
            "科技", "体育", "娱乐", "财经", "教育",
            "健康", "军事", "国际", "社会", "汽车",
            "房产", "游戏"
        )
    }

    // TFLite Interpreter
    private var interpreter: Interpreter? = null

    // 硬件加速 Delegate (持有引用防止被 GC 回收)
    private var nnApiDelegate: NnApiDelegate? = null
    private var gpuDelegate: GpuDelegate? = null

    // 模型输入输出信息
    private lateinit var inputDetails: Array<org.tensorflow.lite.Tensor>
    private lateinit var outputDetails: Array<org.tensorflow.lite.Tensor>

    // 是否已初始化
    private var isInitialized = false

    // 推理加速模式
    enum class AccelerationMode {
        CPU,         // 纯 CPU 推理 (兼容性最好)
        NNAPI,       // NNAPI 硬件加速 (NPU/DSP, 推荐)
        GPU          // GPU 加速 (OpenGL ES)
    }

    /**
     * 初始化: 加载模型文件并创建 Interpreter
     *
     * @param mode 加速模式: CPU / NNAPI / GPU
     * @return 模型文件大小 (KB)，用于 UI 展示
     */
    fun initialize(mode: AccelerationMode = AccelerationMode.NNAPI): Float {
        Log.i(TAG, "初始化推理引擎, 加速模式: $mode")

        // 1. 从 assets 加载模型文件到内存
        val modelBuffer = loadModelFile(MODEL_FILENAME)
        val modelSize = modelBuffer.capacity() / 1024.0f
        Log.i(TAG, "模型已加载: $MODEL_FILENAME (${String.format("%.1f", modelSize)} KB)")

        // 2. 创建 Interpreter 选项，配置硬件加速
        val options = Interpreter.Options()

        when (mode) {
            AccelerationMode.NNAPI -> {
                try {
                    // NNAPI Delegate: 调用手机 NPU/DSP 加速
                    // 需要 Android 8.1 (API 27) 以上
                    val nnApiOptions = NnApiDelegate.Options()
                    nnApiOptions.setAllowFp16(true)
                    nnApiOptions.setUseNnapiCpu(false)  // 不回退到 CPU，强制用 NPU
                    nnApiDelegate = NnApiDelegate(nnApiOptions)
                    options.addDelegate(nnApiDelegate)
                    Log.i(TAG, "NNAPI Delegate 已启用 (NPU/DSP 加速)")
                } catch (e: Exception) {
                    Log.w(TAG, "NNAPI 不可用，回退到 CPU: ${e.message}")
                    // 如果 NNAPI 不可用，自动回退到 CPU
                    options.setNumThreads(4)
                }
            }
            AccelerationMode.GPU -> {
                try {
                    // GPU Delegate: 使用 OpenGL ES 计算
                    val gpuOptions = GpuDelegate.Options()
                    gpuOptions.setPrecisionLossAllowed(true)  // 允许 FP16 精度损失
                    gpuOptions.setInferencePreference(GpuDelegate.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED)
                    gpuDelegate = GpuDelegate(gpuOptions)
                    options.addDelegate(gpuDelegate)
                    Log.i(TAG, "GPU Delegate 已启用 (OpenGL ES 加速)")
                } catch (e: Exception) {
                    Log.w(TAG, "GPU 不可用，回退到 CPU: ${e.message}")
                    options.setNumThreads(4)
                }
            }
            AccelerationMode.CPU -> {
                // CPU 多线程推理
                options.setNumThreads(4)
                Log.i(TAG, "CPU 推理模式 (4线程)")
            }
        }

        // 3. 创建 Interpreter
        interpreter = Interpreter(modelBuffer, options)

        // 4. 获取输入输出张量信息
        inputDetails = interpreter!!.getInputDetails()
        outputDetails = interpreter!!.getOutputDetails()

        Log.i(TAG, "输入张量数: ${inputDetails.size}")
        inputDetails.forEachIndexed { i, detail ->
            Log.i(TAG, "  输入[$i] name=${detail.name()}, shape=${detail.shape().contentToString()}, dtype=${detail.dataType()}")
        }

        Log.i(TAG, "输出张量数: ${outputDetails.size}")
        outputDetails.forEach { detail ->
            Log.i(TAG, "  输出 name=${detail.name()}, shape=${detail.shape().contentToString()}, dtype=${detail.dataType()}")
        }

        isInitialized = true
        return modelSize
    }

    /**
     * 从 assets 目录加载 .tflite 模型文件到 ByteBuffer
     *
     * TFLite 要求模型以 MappedByteBuffer 方式加载，
     * 这样可以直接从文件映射到内存，避免额外的内存拷贝。
     */
    private fun loadModelFile(filename: String): MappedByteBuffer {
        val assetManager = context.assets
        val fileDescriptor = assetManager.openFd(filename)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }

    /**
     * 为指定用户推荐 Top-K 新闻
     *
     * 推理流程:
     *   1. 遍历所有候选物品 (0..N_ITEMS)
     *   2. 为每个 (user, item) 对构建输入张量
     *   3. 调用 tflite.run() 获取预测分数
     *   4. 按分数降序排序，取 Top-K
     *
     * @param userId 用户 ID
     * @param topK 返回前 K 个推荐
     * @param excludeItemIds 需要排除的物品 ID 集合 (已浏览过的)
     * @return 推荐结果列表 + 推理耗时
     */
    fun recommend(
        userId: Int,
        topK: Int = 10,
        excludeItemIds: Set<Int> = emptySet()
    ): InferenceResult {
        check(isInitialized) { "推理引擎未初始化，请先调用 initialize()" }

        val startTime = System.currentTimeMillis()
        val scores = FloatArray(N_ITEMS)
        var inferenceCount = 0

        // ---- 1. 为每个物品计算预测分数 ----
        // 端侧推理采用 batch=1，逐个物品循环推理
        for (itemId in 0 until N_ITEMS) {
            // 跳过已浏览的物品
            if (itemId in excludeItemIds) {
                scores[itemId] = -1.0f
                continue
            }

            // 构建输入特征
            val features = buildFeatureInputs(userId, itemId)

            // 填充输入张量
            for (i in inputDetails.indices) {
                val input = features[i]
                interpreter!!.setTensor(inputDetails[i].index(), input)
            }

            // 执行推理
            interpreter!!.invoke()

            // 读取输出 (sigmoid 分数, 0~1)
            val output = interpreter!!.getTensor(outputDetails[0].index()) as FloatArray
            scores[itemId] = output[0]
            inferenceCount++
        }

        val inferenceTime = System.currentTimeMillis() - startTime

        // ---- 2. 排序取 Top-K ----
        val topResults = scores
            .mapIndexed { idx, score -> RecommendationItem(itemId = idx, score = score) }
            .filter { it.score > 0 }
            .sortedByDescending { it.score }
            .take(topK)

        return InferenceResult(
            recommendations = topResults,
            inferenceTimeMs = inferenceTime,
            inferenceCount = inferenceCount,
            avgInferenceTimeMs = if (inferenceCount > 0) inferenceTime.toFloat() / inferenceCount else 0f
        )
    }

    /**
     * 为单个 (user, item) 对构建输入张量
     *
     * NCF 模型有 7 个 int32 输入:
     *   [0] user_id      — 用户 ID
     *   [1] item_id      — 物品 ID
     *   [2] category     — 新闻类别 (0-11)
     *   [3] age_bucket    — 年龄分桶 (0-9)
     *   [4] gender        — 性别 (0=男, 1=女)
     *   [5] city_tier     — 城市等级 (0-3)
     *   [6] publish_hour  — 发布时段 (0-23)
     *
     * 特征工程说明:
     *   age_bucket = min(9, (uid * 7 + 15) / 5 % 10)  — 与训练时保持一致
     *   gender     = uid % 2
     *   city_tier  = uid % 4
     *   publish_hour = itemId % 24
     *   category  = itemId % 12  (简化: 用 itemId 取模代替真实类别映射)
     *
     * 面试考点:
     *   Q: 端侧预处理为什么要和训练时一致？
     *   A: 模型在训练时学到的权重对应特定的输入分布。
     *      如果预处理方式不一致（如归一化范围不同、分桶方式不同），
     *      会导致输入分布偏移（distribution shift），推理结果不可靠。
     */
    private fun buildFeatureInputs(userId: Int, itemId: Int): Array<Any> {
        // 特征工程: 与 NCF 训练代码中的 _get_feature_values() 保持一致
        val categoryId = itemId % N_CATEGORIES
        val ageBucket = min(9, (userId * 7 + 15) / 5 % 10)
        val gender = userId % 2
        val cityTier = userId % 4
        val publishHour = itemId % 24

        // 构建 7 个 int32 输入张量，每个 shape = [1, 1]
        return arrayOf(
            intArrayOf(userId),         // [0] user_id
            intArrayOf(itemId),         // [1] item_id
            intArrayOf(categoryId),     // [2] category
            intArrayOf(ageBucket),      // [3] age_bucket
            intArrayOf(gender),         // [4] gender
            intArrayOf(cityTier),       // [5] city_tier
            intArrayOf(publishHour)     // [6] publish_hour
        )
    }

    /**
     * 快速推理: 只为指定物品列表打分 (不需要遍历全部物品)
     *
     * 适用场景: 召回阶段已经筛出候选集，只需对候选集精排
     */
    fun scoreItems(
        userId: Int,
        candidateItemIds: List<Int>
    ): Pair<List<RecommendationItem>, Long> {
        check(isInitialized) { "推理引擎未初始化" }

        val startTime = System.currentTimeMillis()
        val results = mutableListOf<RecommendationItem>()

        for (itemId in candidateItemIds) {
            if (itemId < 0 || itemId >= N_ITEMS) continue

            val features = buildFeatureInputs(userId, itemId)
            for (i in inputDetails.indices) {
                interpreter!!.setTensor(inputDetails[i].index(), features[i])
            }
            interpreter!!.invoke()

            val output = interpreter!!.getTensor(outputDetails[0].index()) as FloatArray
            results.add(RecommendationItem(itemId = itemId, score = output[0]))
        }

        val inferenceTime = System.currentTimeMillis() - startTime
        return Pair(results.sortedByDescending { it.score }, inferenceTime)
    }

    /**
     * 释放资源
     *
     * 必须在 Activity.onDestroy() 中调用，否则会造成 native 内存泄漏。
     * Interpreter 和 Delegate 底层都持有 native 资源，不靠 GC 回收。
     */
    fun close() {
        Log.i(TAG, "释放推理引擎资源")
        interpreter?.close()
        interpreter = null
        nnApiDelegate?.close()
        nnApiDelegate = null
        gpuDelegate?.close()
        gpuDelegate = null
        isInitialized = false
    }

    /**
     * 获取模型信息 (用于 UI 展示)
     */
    fun getModelInfo(): String {
        if (!isInitialized) return "未初始化"

        val inputInfo = inputDetails.joinToString("\n") { d ->
            "  ${d.name()}: shape=${d.shape().contentToString()}"
        }

        val outputInfo = outputDetails.joinToString("\n") { d ->
            "  ${d.name()}: shape=${d.shape().contentToString()}"
        }

        return "输入张量:\n$inputInfo\n输出张量:\n$outputInfo"
    }
}
