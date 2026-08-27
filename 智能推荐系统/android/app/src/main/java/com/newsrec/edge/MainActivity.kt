package com.newsrec.edge

import android.os.Bundle
import android.util.Log
import android.view.View
import android.widget.ArrayAdapter
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.newsrec.edge.databinding.ActivityMainBinding
import kotlin.concurrent.thread

/**
 * 端侧新闻推荐 Demo — 主界面
 *
 * 功能:
 *   1. 选择加速模式 (CPU / NNAPI / GPU)
 *   2. 输入用户 ID，点击推荐
 *   3. 展示 Top-K 推荐结果
 *   4. 显示模型大小、推理耗时、平均推理时间
 *
 * 面试展示要点:
 *   - 展示完整的端侧推理链路: 模型加载 → 预处理 → 推理 → 后处理
 *   - 对比不同加速模式的性能差异 (CPU vs NNAPI vs GPU)
 *   - 强调模型只有 ~14KB，完全离线推理，数据不出设备 (隐私优势)
 */
class MainActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "MainActivity"
        private const val TOP_K = 10
    }

    private lateinit var binding: ActivityMainBinding
    private var engine: RecommendationEngine? = null
    private var modelSizeKB = 0f

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        setupAccelerationModeSpinner()
        setupRecommendButton()
    }

    /**
     * 加速模式下拉选择
     */
    private fun setupAccelerationModeSpinner() {
        val modes = arrayOf("NNAPI (NPU/DSP)", "CPU (4线程)", "GPU (OpenGL ES)")
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, modes)
        binding.spinnerAcceleration.adapter = adapter
    }

    /**
     * 推荐按钮点击
     */
    private fun setupRecommendButton() {
        binding.btnRecommend.setOnClickListener {
            val userIdText = binding.editUserId.text.toString()
            if (userIdText.isBlank()) {
                Toast.makeText(this, "请输入用户ID", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }

            val userId = userIdText.toIntOrNull()
            if (userId == null || userId < 0 || userId >= 1000) {
                Toast.makeText(this, "用户ID范围: 0-999", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }

            // 获取加速模式
            val mode = when (binding.spinnerAcceleration.selectedItemPosition) {
                0 -> RecommendationEngine.AccelerationMode.NNAPI
                1 -> RecommendationEngine.AccelerationMode.CPU
                2 -> RecommendationEngine.AccelerationMode.GPU
                else -> RecommendationEngine.AccelerationMode.CPU
            }

            // 在后台线程执行推理 (避免阻塞 UI)
            binding.progressOverlay.visibility = View.VISIBLE
            binding.txtStatus.text = "正在加载模型..."

            thread {
                try {
                    // 1. 初始化引擎 (首次运行)
                    if (engine == null) {
                        engine = RecommendationEngine(this@MainActivity)
                        modelSizeKB = engine!!.initialize(mode)
                    }

                    // 2. 执行推荐推理
                    runOnUiThread { binding.txtStatus.text = "正在推理 (${mode.name})..." }

                    val result = engine!!.recommend(
                        userId = userId,
                        topK = TOP_K,
                        excludeItemIds = emptySet()
                    )

                    // 3. 在 UI 线程展示结果
                    runOnUiThread {
                        binding.progressOverlay.visibility = View.GONE
                        displayResult(result, userId, mode)
                    }

                } catch (e: Exception) {
                    Log.e(TAG, "推理失败", e)
                    runOnUiThread {
                        binding.progressOverlay.visibility = View.GONE
                        binding.txtStatus.text = "推理失败: ${e.message}"
                        Toast.makeText(this@MainActivity, "错误: ${e.message}", Toast.LENGTH_LONG).show()
                    }
                }
            }
        }
    }

    /**
     * 展示推荐结果
     */
    private fun displayResult(result: InferenceResult, userId: Int, mode: RecommendationEngine.AccelerationMode) {
        val modeName = when (mode) {
            RecommendationEngine.AccelerationMode.NNAPI -> "NNAPI"
            RecommendationEngine.AccelerationMode.CPU -> "CPU"
            RecommendationEngine.AccelerationMode.GPU -> "GPU"
        }

        // 性能信息
        binding.txtModelInfo.text = String.format(
            "模型大小: %.1f KB | 加速: %s\n" +
            "推理 %d 个物品, 总耗时: %s\n" +
            "平均每条推理: %s",
            modelSizeKB, modeName,
            result.inferenceCount, result.getFormattedTotalTime(),
            result.getFormattedAvgTime()
        )

        // 推荐列表
        val sb = StringBuilder()
        sb.append("为用户 #$userId 推荐的 Top-$TOP_K 新闻:\n\n")

        result.recommendations.forEachIndexed { index, item ->
            sb.append(String.format(
                "%d. 新闻 #%d  [%s]  分数: %s\n",
                index + 1, item.itemId, item.getCategoryName(), item.getFormattedScore()
            ))
        }

        binding.txtResults.text = sb.toString()
        binding.txtStatus.text = "推荐完成"
    }

    override fun onDestroy() {
        super.onDestroy()
        engine?.close()
        engine = null
    }
}
