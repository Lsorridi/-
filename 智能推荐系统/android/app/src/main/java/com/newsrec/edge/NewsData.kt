package com.newsrec.edge

/**
 * 推荐结果项
 */
data class RecommendationItem(
    val itemId: Int,
    val score: Float
) {
    /** 获取类别名称 */
    fun getCategoryName(): String {
        val categories = arrayOf(
            "科技", "体育", "娱乐", "财经", "教育",
            "健康", "军事", "国际", "社会", "汽车",
            "房产", "游戏"
        )
        return categories[itemId % categories.size]
    }

    /** 格式化的分数 */
    fun getFormattedScore(): String {
        return String.format("%.4f", score)
    }
}

/**
 * 推理结果
 */
data class InferenceResult(
    val recommendations: List<RecommendationItem>,
    val inferenceTimeMs: Long,
    val inferenceCount: Int,
    val avgInferenceTimeMs: Float
) {
    /** 格式化的总推理时间 */
    fun getFormattedTotalTime(): String {
        return if (inferenceTimeMs < 1000) {
            "${inferenceTimeMs}ms"
        } else {
            String.format("%.2fs", inferenceTimeMs / 1000.0)
        }
    }

    /** 格式化的平均推理时间 */
    fun getFormattedAvgTime(): String {
        return String.format("%.2fms", avgInferenceTimeMs)
    }
}
