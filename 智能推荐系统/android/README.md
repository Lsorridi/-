# 端侧新闻推荐 Android 部署指南

## 项目结构

```
android/
├── app/
│   ├── build.gradle                          # TFLite 依赖 + 构建配置
│   ├── proguard-rules.pro                    # 混淆规则
│   └── src/main/
│       ├── AndroidManifest.xml               # 清单文件
│       ├── assets/
│       │   └── model_int8.tflite             # INT8 量化模型 (14KB)
│       ├── java/com/newsrec/edge/
│       │   ├── RecommendationEngine.kt       # 推理引擎核心
│       │   ├── MainActivity.kt              # UI 界面
│       │   └── NewsData.kt                  # 数据类
│       └── res/layout/
│           └── activity_main.xml            # 布局文件
├── build.gradle                             # 项目级配置
├── settings.gradle                          # Gradle 设置
├── gradle.properties                        # Gradle 属性
└── gradle/wrapper/
    └── gradle-wrapper.properties             # Gradle 版本
```

## 环境要求

- Android Studio Hedgehog (2023.1) 或更高
- Android SDK 34 (compileSdk)
- JDK 8+
- 最低运行设备: Android 7.0 (API 24)
- NNAPI 加速需: Android 8.1+ (API 27)

## 快速开始

1. 用 Android Studio 打开 `android/` 目录
2. 等待 Gradle 同步完成
3. 连接 Android 手机 (开启 USB 调试) 或启动模拟器
4. 点击 Run 运行
```

## 六步部署流程

### Step 1: 集成 TFLite 依赖 (build.gradle)

```gradle
dependencies {
    implementation 'org.tensorflow:tensorflow-lite:2.13.0'
    implementation 'org.tensorflow:tensorflow-lite-support:0.4.4'
    implementation 'org.tensorflow:tensorflow-lite-gpu:2.13.0'
}
```

关键配置: `aaptOptions { noCompress "tflite" }` 防止模型文件在 APK 打包时被压缩，否则 TFLite 无法通过内存映射加载。

### Step 2: 加载模型 (RecommendationEngine.kt)

```kotlin
private fun loadModelFile(filename: String): MappedByteBuffer {
    val assetManager = context.assets
    val fileDescriptor = assetManager.openFd(filename)
    val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
    val fileChannel = inputStream.channel
    return fileChannel.map(
        FileChannel.MapMode.READ_ONLY,
        fileDescriptor.startOffset,
        fileDescriptor.declaredLength
    )
}

val tflite = Interpreter(modelBuffer, options)
```

使用 MappedByteBuffer 的原因: 内存映射文件，避免完整文件复制到内存，加载速度快，且可以被多个 Interpreter 共享。

### Step 3: 输入预处理 (buildFeatureInputs)

NCF 模型有 7 个 int32 输入:

| 序号 | 输入名 | Shape | 取值范围 | 计算方式 |
|------|--------|-------|---------|---------|
| 0 | user_id | [1,1] | 0-999 | 直接传入 |
| 1 | item_id | [1,1] | 0-499 | 遍历候选物品 |
| 2 | category | [1,1] | 0-11 | itemId % 12 |
| 3 | age_bucket | [1,1] | 0-9 | min(9, (uid*7+15)/5%10) |
| 4 | gender | [1,1] | 0-1 | uid % 2 |
| 5 | city_tier | [1,1] | 0-3 | uid % 4 |
| 6 | publish_hour | [1,1] | 0-23 | itemId % 24 |

预处理必须与训练时一致，否则会导致分布偏移 (distribution shift)。

### Step 4: 执行推理

```kotlin
// 填充输入张量
for (i in inputDetails.indices) {
    interpreter!!.setTensor(inputDetails[i].index(), features[i])
}

// 执行推理
interpreter!!.invoke()

// 读取输出 (sigmoid 分数, 0~1)
val output = interpreter!!.getTensor(outputDetails[0].index()) as FloatArray
scores[itemId] = output[0]
```

端侧采用 batch=1 逐个物品推理，而不是大 batch。原因: 内存占用小，CPU 缓存友好。

### Step 5: 后处理 — Top-K 排序

```kotlin
val topResults = scores
    .mapIndexed { idx, score -> RecommendationItem(itemId = idx, score = score) }
    .filter { it.score > 0 }
    .sortedByDescending { it.score }
    .take(topK)
```

排除已浏览物品 (excludeItemIds)，按 sigmoid 分数降序排列。

### Step 6: 硬件加速 (NNAPI Delegate)

```kotlin
val nnApiOptions = NnApiDelegate.Options()
nnApiOptions.setAllowFp16(true)
nnApiOptions.setUseNnapiCpu(false)
nnApiDelegate = NnApiDelegate(nnApiOptions)
options.addDelegate(nnApiDelegate)

val tflite = Interpreter(modelBuffer, options)
```

NNAPI 将推理操作分发给手机 NPU/DSP/GPU，推理速度提升 2-5 倍。

## 面试核心考点

### Q: TFLite Interpreter 工作原理?
A: 加载 FlatBuffer 格式的 .tflite 模型，解析为内存中的计算图。通过 setTensor() 填充输入，invoke() 执行前向推理，getTensor() 读取输出。

### Q: NNAPI Delegate 的作用?
A: Android Neural Networks API 是 Android 8.1+ 的硬件抽象层，将推理操作分发给 NPU/DSP/GPU。在 OPPO/高通骁龙手机上调用 NPU，推理提速 2-5 倍。

### Q: 为什么端侧用 batch=1?
A: 单用户场景，batch=1 内存最小且 CPU 缓存友好。为所有物品打分采用循环推理。

### Q: INT8 量化的优势?
A: 模型体积缩小 4 倍 (14KB vs 原始模型)，推理速度更快 (INT8 运算比 FP32 快 2-3x)，且精度损失通常 <1%。

### Q: 端侧推荐 vs 云端推荐?
A: 端侧优势: 零延迟、隐私保护 (数据不出设备)、离线可用、省带宽。云端优势: 模型更大、实时更新、全局数据。
