"""
NCF 模型导出为 TFLite (端侧部署用)
====================================
将训练好的 NCF 模型导出为 .tflite 格式，并应用 INT8 量化。

使用方法:
    python scripts/export_tflite.py

输出:
    checkpoints/model_ncf_int8.tflite  — 量化后的端侧模型
    checkpoints/model_ncf_fp16.tflite  — FP16 量化模型（GPU友好）

面试考点:
    Q: 为什么要导出为 TFLite？
    A: TFLite 是专为移动端优化的推理引擎，去除了 TensorFlow 训练相关的冗余算子，
       模型体积更小、推理更快、功耗更低。

    Q: INT8 量化的 representative_dataset 是什么？
    A: 量化需要一批校准数据来确定每层的 scale 和 zero_point。
       representative_dataset 提供了与训练数据分布一致的样本，让量化校准更准确。
"""

import sys
import os
import numpy as np
import json

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    print("错误: 请先安装 TensorFlow")
    print("  pip install tensorflow")
    sys.exit(1)

from src.data_generator import NewsDataGenerator
from src.preprocessing import RecommendationPreprocessor
from src.models.matrix_factorization import LatentFactorModel
from src.config import NCFConfig, DataConfig


# ============================================================
# 1. 训练一个 NCF 模型（或加载已有的）
# ============================================================
def train_ncf_model():
    """训练 NCF 模型并返回模型实例 + 预处理数据"""
    print("=" * 60)
    print("[步骤 1] 生成数据并训练 NCF 模型")
    print("=" * 60)

    gen = NewsDataGenerator(seed=42)
    users, items, interactions = gen.generate()

    preprocessor = RecommendationPreprocessor()
    data = preprocessor.fit_transform(users, items, interactions)

    print(f"  用户数: {data['n_users']}, 物品数: {data['n_items']}")

    # 构建 NCF 模型
    from src.models.ncf import NeuralCollaborativeFiltering

    ncf = NeuralCollaborativeFiltering(
        n_users=data["n_users"],
        n_items=data["n_items"],
        embedding_dim=NCFConfig.EMBEDDING_DIM,
        gmf_layers=NCFConfig.GMF_LAYERS,
        mlp_layers=NCFConfig.MLP_LAYERS,
        fusion_layers=NCFConfig.FUSION_LAYERS,
        lr=NCFConfig.LEARNING_RATE,
        dropout=NCFConfig.DROPOUT_RATE,
        epochs=10,  # 减少训练轮数用于快速演示
        batch_size=NCFConfig.BATCH_SIZE,
    )

    ncf.train(data["train"], data["user_features"], data["item_features"])

    # 记录特征映射
    item_cat_map = getattr(ncf, '_item_cat_map', {})

    return ncf.model, data, item_cat_map


# ============================================================
# 2. 导出为 TFLite (INT8 量化)
# ============================================================
def export_to_tflite(model, data, item_cat_map, output_dir="checkpoints"):
    """将 Keras 模型导出为 TFLite 格式"""

    os.makedirs(output_dir, exist_ok=True)

    n_users = data["n_users"]
    n_items = data["n_items"]

    print("\n" + "=" * 60)
    print("[步骤 2] 导出 TFLite 模型")
    print("=" * 60)

    # ---- 2.1 保存 FP32 SavedModel ----
    saved_model_path = os.path.join(output_dir, "ncf_saved_model")
    model.save(saved_model_path)
    print(f"  SavedModel 已保存: {saved_model_path}")

    # ---- 2.2 FP32 TFLite (基准) ----
    converter_fp32 = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_fp32 = converter_fp32.convert()
    fp32_path = os.path.join(output_dir, "model_ncf_fp32.tflite")
    with open(fp32_path, 'wb') as f:
        f.write(tflite_fp32)
    print(f"  FP32 TFLite: {os.path.getsize(fp32_path) / 1024:.1f} KB")

    # ---- 2.3 INT8 量化 TFLite ----
    converter_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
    converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]

    # 提供校准数据集（代表性数据）
    def representative_dataset():
        """生成校准数据样本"""
        n_samples = 100
        for _ in range(n_samples):
            uid = np.random.randint(0, n_users)
            iid = np.random.randint(0, n_items)
            cat = item_cat_map.get(iid, iid % 12)
            age = min(9, (uid * 7 + 15) // 5 % 10)
            gender = uid % 2
            city = uid % 4
            hour = iid % 24

            yield [
                np.array([uid], dtype=np.int32).reshape(1, 1),   # user_id
                np.array([iid], dtype=np.int32).reshape(1, 1),   # item_id
                np.array([cat], dtype=np.int32).reshape(1, 1),   # category
                np.array([age], dtype=np.int32).reshape(1, 1),    # age_bucket
                np.array([gender], dtype=np.int32).reshape(1, 1), # gender
                np.array([city], dtype=np.int32).reshape(1, 1),   # city_tier
                np.array([hour], dtype=np.int32).reshape(1, 1),   # publish_hour
            ]

    converter_int8.representative_dataset = representative_dataset
    converter_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter_int8.inference_input_type = tf.int32
    converter_int8.inference_output_type = tf.float32

    tflite_int8 = converter_int8.convert()
    int8_path = os.path.join(output_dir, "model_ncf_int8.tflite")
    with open(int8_path, 'wb') as f:
        f.write(tflite_int8)
    int8_size = os.path.getsize(int8_path) / 1024
    print(f"  INT8 TFLite: {int8_size:.1f} KB")

    # ---- 2.4 FP16 量化 TFLite (GPU 友好) ----
    converter_fp16 = tf.lite.TFLiteConverter.from_keras_model(model)
    converter_fp16.optimizations = [tf.lite.Optimize.DEFAULT]
    converter_fp16.target_spec.supported_types = [tf.float16]
    tflite_fp16 = converter_fp16.convert()
    fp16_path = os.path.join(output_dir, "model_ncf_fp16.tflite")
    with open(fp16_path, 'wb') as f:
        f.write(tflite_fp16)
    fp16_size = os.path.getsize(fp16_path) / 1024
    print(f"  FP16 TFLite: {fp16_size:.1f} KB")

    # ---- 2.5 压缩比 ----
    fp32_size = os.path.getsize(fp32_path) / 1024
    print(f"\n  压缩比 (INT8/FP32): {fp32_size / int8_size:.1f}x")
    print(f"  压缩比 (FP16/FP32): {fp32_size / fp16_size:.1f}x")

    # ---- 2.6 导出模型元数据 (供 Android 端使用) ----
    metadata = {
        "model_name": "NCF_News_Recommendation",
        "model_version": "1.0",
        "n_users": n_users,
        "n_items": n_items,
        "n_categories": DataConfig.N_CATEGORIES,
        "inputs": [
            {"name": "user_id", "dtype": "int32", "shape": [1, 1]},
            {"name": "item_id", "dtype": "int32", "shape": [1, 1]},
            {"name": "category", "dtype": "int32", "shape": [1, 1]},
            {"name": "age_bucket", "dtype": "int32", "shape": [1, 1]},
            {"name": "gender", "dtype": "int32", "shape": [1, 1]},
            {"name": "city_tier", "dtype": "int32", "shape": [1, 1]},
            {"name": "publish_hour", "dtype": "int32", "shape": [1, 1]},
        ],
        "output": {"name": "prediction", "dtype": "float32", "shape": [1, 1]},
        "category_names": ["科技", "体育", "娱乐", "财经", "教育",
                          "健康", "军事", "国际", "社会", "汽车",
                          "房产", "游戏"],
        "int8_model_path": "model_ncf_int8.tflite",
        "int8_model_size_kb": round(int8_size, 1),
        "fp16_model_path": "model_ncf_fp16.tflite",
        "fp16_model_size_kb": round(fp16_size, 1),
        "fp32_model_size_kb": round(fp32_size, 1),
        "compression_ratio": round(fp32_size / int8_size, 1),
    }

    metadata_path = os.path.join(output_dir, "model_metadata.json")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"\n  模型元数据已保存: {metadata_path}")

    # ---- 2.7 验证 TFLite 推理 ----
    print("\n" + "-" * 40)
    print("验证 TFLite INT8 推理:")
    print("-" * 40)

    interpreter = tf.lite.Interpreter(model_path=int8_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print(f"  输入张量数: {len(input_details)}")
    for i, d in enumerate(input_details):
        print(f"    [{i}] {d['name']}: shape={d['shape']}, dtype={d['dtype']}")

    print(f"  输出张量数: {len(output_details)}")
    for d in output_details:
        print(f"    {d['name']}: shape={d['shape']}, dtype={d['dtype']}")

    # 测试推理
    test_uid = 42
    test_iid = 100
    test_cat = item_cat_map.get(test_iid, test_iid % 12)
    test_age = min(9, (test_uid * 7 + 15) // 5 % 10)
    test_gender = test_uid % 2
    test_city = test_uid % 4
    test_hour = test_iid % 24

    test_inputs = [
        np.array([[test_uid]], dtype=np.int32),
        np.array([[test_iid]], dtype=np.int32),
        np.array([[test_cat]], dtype=np.int32),
        np.array([[test_age]], dtype=np.int32),
        np.array([[test_gender]], dtype=np.int32),
        np.array([[test_city]], dtype=np.int32),
        np.array([[test_hour]], dtype=np.int32),
    ]

    for detail, data_arr in zip(input_details, test_inputs):
        interpreter.set_tensor(detail['index'], data_arr)

    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    print(f"\n  测试输入: user={test_uid}, item={test_iid}")
    print(f"  推理输出: {output[0][0]:.6f}")

    return int8_path, metadata


if __name__ == "__main__":
    model, data, item_cat_map = train_ncf_model()
    export_to_tflite(model, data, item_cat_map)
    print("\n" + "=" * 60)
    print("导出完成！")
    print("将 checkpoints/model_ncf_int8.tflite 复制到 Android 项目的 assets/ 目录")
    print("=" * 60)
