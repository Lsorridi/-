# TFLite ProGuard 规则

# 保留 TFLite 相关类
-keep class org.tensorflow.lite.** { *; }
-keep class org.tensorflow.lite.support.** { *; }
-keep class org.tensorflow.lite.gpu.** { *; }
-keep class org.tensorflow.lite.nnapi.** { *; }

# 保留模型数据类
-keep class com.newsrec.edge.NewsData$* { *; }
-keep class com.newsrec.edge.NewsData { *; }

# 保留 RecommendationEngine 枚举
-keep class com.newsrec.edge.RecommendationEngine$AccelerationMode { *; }
