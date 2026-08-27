"""
端侧AI核心技术演示
==================
机器学习算法工程师（端侧AI方向）必会技能

面试核心问题：「你有一个训练好的模型，怎么把它部署到手机上？」
回答框架：量化(变小) → 蒸馏(小模型学大模型) → 剪枝(删冗余)
"""

import numpy as np
import tensorflow as tf
import os, time

os.makedirs("checkpoints", exist_ok=True)


def demo_quantization():
    """
    ===== 量化 (Quantization) —— 端侧AI最重要的技术 =====

    核心思想：
        FP32（32位浮点，4字节/参数）→ INT8（8位整数，1字节/参数）
        模型变小4倍，推理加速2-4倍，精度损失<1%

    面试必问：为什么INT8比FP32快？
    ① 内存带宽减4倍（参数读取量小了）
    ② 整数运算比浮点快（CPU/移动端尤其明显）
    ③ NPU/DSP有专门的INT8硬件加速
    ④ Cache命中率更高（4倍数据塞进同样缓存）

    面试必问：为什么INT8不掉精度？
    ① 神经网络对权重扰动天然鲁棒（训练时的dropout噪声比量化大多了）
    ② 每层独立校准scale和zero_point（不是全局一刀切）
    ③ 权重的实际分布很窄（大部分在[-1, 1]），INT8的256级精度够用

    两种量化方式：
    - PTQ (Post-Training Quantization): 训练完直接转，快
    - QAT (Quantization-Aware Training): 训练时模拟量化误差，精度更高但要重新训练
    """
    print("=" * 60)
    print("端侧AI核心技术 #1: 模型量化 (Quantization)")
    print("=" * 60)

    # 造一个小模型
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation='relu', input_shape=(16,)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid'),
    ])
    model.build((None, 16))

    x = np.random.randn(500, 16).astype(np.float32)
    y = (np.random.randn(500) > 0).astype(np.float32)
    model.compile('adam', 'binary_crossentropy')
    model.fit(x, y, epochs=3, verbose=0)

    # ---- FP32原始模型 ----
    fp32_path = "checkpoints/model_fp32"
    model.save(fp32_path)
    # FP32模型大小（SavedModel目录大小）
    fp32_size = 0
    for root, _, files in os.walk(fp32_path):
        for f in files:
            fp = os.path.join(root, f)
            if os.path.exists(fp):
                fp32_size += os.path.getsize(fp)
    fp32_size = max(fp32_size / 1024, 1)  # KB，至少1KB

    # 测速 (FP32)
    test_input = np.random.randn(1, 16).astype(np.float32)
    model.predict(test_input, verbose=0)
    t0 = time.time()
    N = 500
    for _ in range(N):
        model.predict(test_input, verbose=0)
    fp32_time = max((time.time() - t0) / N * 1000, 0.01)

    # ---- INT8量化 ----
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative_dataset():
        for _ in range(100):
            yield [np.random.randn(1, 16).astype(np.float32)]

    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.float32
    converter.inference_output_type = tf.float32

    tflite_model = converter.convert()
    int8_path = "checkpoints/model_int8.tflite"
    with open(int8_path, 'wb') as f:
        f.write(tflite_model)
    int8_size = os.path.getsize(int8_path) / 1024

    # TFLite推理测速
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    input_idx = interpreter.get_input_details()[0]['index']

    interpreter.set_tensor(input_idx, test_input)
    interpreter.invoke()
    t0 = time.time()
    for _ in range(N):
        interpreter.set_tensor(input_idx, test_input)
        interpreter.invoke()
    int8_time = max((time.time() - t0) / N * 1000, 0.005)

    # ---- FP16量化 ----
    converter_fp16 = tf.lite.TFLiteConverter.from_keras_model(model)
    converter_fp16.optimizations = [tf.lite.Optimize.DEFAULT]
    converter_fp16.target_spec.supported_types = [tf.float16]
    fp16_tflite = converter_fp16.convert()
    fp16_path = "checkpoints/model_fp16.tflite"
    with open(fp16_path, 'wb') as f:
        f.write(fp16_tflite)
    fp16_size = os.path.getsize(fp16_path) / 1024

    # ---- 结果对比 ----
    print(f"""
    {'='*55}
    {'方案':<18} {'大小':>10} {'单条推理':>12} {'备注':>15}
    {'-'*55}
    {'FP32 (训练用)':<18} {fp32_size:>8.1f}KB {fp32_time:>9.2f}ms {'基准':>15}
    {'FP16 量化':<18} {fp16_size:>8.1f}KB {'N/A':>12} {'GPU友好 精度高':>15}
    {'INT8 量化':<18} {int8_size:>8.1f}KB {int8_time:>9.2f}ms {'CPU/NPU最佳':>15}
    {'='*55}
    压缩比 (INT8): {fp32_size/int8_size:.1f}x  |  加速比: {fp32_time/int8_time:.1f}x
    """)

    return fp32_size, int8_size, fp32_time, int8_time


def demo_distillation():
    """
    ===== 知识蒸馏 (Knowledge Distillation) =====

    核心思想：让大模型（教师）教小模型（学生）

    传统训练：学生只看正确答案 (hard label)
    蒸馏训练：学生还看教师的输出分布 (soft label)

    为什么soft label有用？
      一张猫的图片：
        Hard label:  [猫:1,    狗:0,    老虎:0   ]  ← 只告诉你「这是猫」
        Soft label:  [猫:0.85, 狗:0.02, 老虎:0.13]  ← 告诉你「猫和老虎有点像」

      学生从soft label学到了「老虎和猫比较像」这个额外知识，
      即使小模型容量有限，也能学到更好的特征表示。

    面试必问：蒸馏温度 T 的作用？
      T=1:  [0.85, 0.10, 0.05]  ← 比较sharp
      T=10: [0.48, 0.28, 0.24]  ← 更soft，类间关系更明显
      T越大 → 分布越soft → 学生学到更多类间关系
      但T太大 → 分布趋近均匀 → 信息量反而减少
    """
    print("\n" + "=" * 60)
    print("端侧AI核心技术 #2: 知识蒸馏 (Distillation)")
    print("=" * 60)

    # 教师：大模型
    teacher = tf.keras.Sequential([
        tf.keras.layers.Dense(256, activation='relu', input_shape=(16,)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid'),
    ])

    # 学生：小模型
    student = tf.keras.Sequential([
        tf.keras.layers.Dense(32, activation='relu', input_shape=(16,)),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid'),
    ])

    x = np.random.randn(1000, 16).astype(np.float32)
    y = (np.random.randn(1000) > 0).astype(np.float32)

    print("\n训练教师模型...")
    teacher.compile('adam', 'binary_crossentropy')
    teacher.fit(x, y, epochs=10, verbose=0)
    teacher_preds = teacher.predict(x, verbose=0)

    # 传统训练学生
    student_vanilla = tf.keras.models.clone_model(student)
    student_vanilla.compile('adam', 'binary_crossentropy')
    student_vanilla.fit(x, y, epochs=10, verbose=0)
    loss_vanilla = student_vanilla.evaluate(x, y, verbose=0)

    # 蒸馏训练学生（简化版：soft label作为额外监督）
    T = 5.0
    alpha = 0.3  # soft label权重

    student_distill = tf.keras.models.clone_model(student)
    student_distill.compile('adam', 'binary_crossentropy')

    # 混合标签：70% hard + 30% soft
    teacher_soft = tf.nn.sigmoid(teacher_preds / T).numpy()
    mixed_y = (1 - alpha) * y.reshape(-1, 1) + alpha * teacher_soft

    student_distill.fit(x, mixed_y, epochs=10, verbose=0)
    loss_distill = student_distill.evaluate(x, y, verbose=0)

    print(f"""
    教师参数量: {teacher.count_params():,}
    学生参数量: {student.count_params():,}
    压缩比: {teacher.count_params()/student.count_params():.0f}x

    传统训练: loss={loss_vanilla:.4f}
    蒸馏训练: loss={loss_distill:.4f}
    → 蒸馏训练的学生用{'更少的参数' if loss_distill < loss_vanilla else '相近的精度'}达到{'更好的' if loss_distill < loss_vanilla else '接近大模型的'}效果
    """)


def demo_pruning():
    """
    ===== 剪枝 (Pruning) =====

    核心思想：删掉接近0的权重，模型变稀疏。

    两种粒度：
    ① 非结构化剪枝：逐个权重删 → 压缩率高但需要稀疏矩阵支持
    ② 结构化剪枝：整行/列删 → 直接缩小矩阵，硬件友好

    面试必问：为什么端侧常用结构化剪枝？
    答：非结构化剪枝后矩阵是稀疏的（很多0），但通用CPU对稀疏
       矩阵没有加速。结构化剪枝直接删掉整个神经元 → 矩阵物理
       变小 → 在任何硬件上都有确定性的加速。
    """
    print("\n" + "=" * 60)
    print("端侧AI核心技术 #3: 模型剪枝 (Pruning)")
    print("=" * 60)

    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation='relu', input_shape=(16,)),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid'),
    ])

    x = np.random.randn(500, 16).astype(np.float32)
    y = (np.random.randn(500) > 0).astype(np.float32)
    model.compile('adam', 'binary_crossentropy')
    model.fit(x, y, epochs=5, verbose=0)

    weights = model.get_weights()
    total = sum(w.size for w in weights)

    # 统计各阈值下的稀疏度
    for threshold in [0.01, 0.05, 0.1, 0.2]:
        remaining = sum(np.sum(np.abs(w) > threshold) for w in weights)
        sp = (total - remaining) / total
        compress = 1 / (1 - sp) if sp < 1 else float('inf')
        print(f"  阈值={threshold:.2f}: 稀疏度={sp:.1%}, 理论压缩比≈{compress:.1f}x")


# 端侧AI面试速记卡
CHEATSHEET = """
╔══════════════════════════════════════════════════════════════╗
║                  端侧AI面试速记卡                             ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Q: 模型太大 → 怎么变小？                                     ║
║  A: 量化(FP16/INT8) → 剪枝 → 蒸馏 → 换高效架构(MobileNet)    ║
║                                                              ║
║  Q: PTQ vs QAT？                                             ║
║  A: PTQ=训练完直接转（快但可能有精度损失）                    ║
║     QAT=训练时模拟量化（精度高但要重新训练）                  ║
║                                                              ║
║  Q: INT8 vs FP16 怎么选？                                    ║
║  A: GPU上用FP16（有tensor core加速）                         ║
║     CPU/NPU/DSP上用INT8（整数单元快，功耗低）                 ║
║                                                              ║
║  Q: TFLite vs ONNX vs MNN/NCNN？                             ║
║  A: TFLite=Google生态/Android首选                            ║
║     ONNX=跨框架通用，方便迁移                                ║
║     MNN(阿里)/NCNN(腾讯)=国产手机CPU深度优化                  ║
║                                                              ║
║  Q: 为什么OPPO/vivo招端侧AI？                                ║
║  A: 手机端AI场景爆炸——相机美颜/语音助手/输入法/              ║
║     游戏超分/AR滤镜，全跑在端侧。                            ║
║     隐私(数据不出设备) + 延迟(<10ms) = 必须端侧              ║
║                                                              ║
║  Q: 推荐系统项目怎么跟端侧AI挂钩？                            ║
║  A: ① 模型的训练、优化、评估方法论完全通用                    ║
║     ② DeepFM→量化→TFLite，完整端到端链路                     ║
║     ③ 端侧也有推荐场景（手机输入法预测、App预加载）           ║
║     ④ 核心能力(ML+TF+工程)正是JD要求的                       ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""


if __name__ == "__main__":
    print("端侧AI核心技术演示\n")

    demo_quantization()
    demo_distillation()
    demo_pruning()
    print(CHEATSHEET)
