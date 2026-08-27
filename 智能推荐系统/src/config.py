"""
全局配置文件
============
集中管理所有超参数、路径和模型配置。
面试中这体现了「工程化思维」——参数与代码解耦，便于调参实验。
"""

import os

# ========== 路径配置 ==========
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "checkpoints")
LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ========== 数据配置 ==========
class DataConfig:
    """数据生成与预处理参数"""
    N_USERS = 1000           # 用户数
    N_ITEMS = 500            # 新闻文章数（适度减少物品池）
    N_INTERACTIONS = 60000   # 交互记录数
    N_CATEGORIES = 12        # 新闻类别数（科技/体育/娱乐等）
    N_TAGS = 50              # 标签数

    # 用户特征维度
    USER_FEATURES = ["age", "gender", "city_tier", "active_days"]
    # 物品特征维度
    ITEM_FEATURES = ["category", "tags", "publish_hour", "title_len", "source_quality"]

    # 数据切分比例
    TRAIN_RATIO = 0.8
    VAL_RATIO = 0.1
    TEST_RATIO = 0.1

    # 负采样比例（训练时每个正样本配多少个负样本）
    NEG_SAMPLING_RATIO = 6


# ========== 模型超参数 ==========
class LFMConfig:
    """隐语义模型(LFM) / 矩阵分解 超参数"""
    EMBEDDING_DIM = 128      # 隐向量维度
    LEARNING_RATE = 0.001    # Adam优化器学习率
    LAMBDA_REG = 0.005       # L2正则化系数
    EPOCHS = 60              # 训练轮数（配合early stopping）
    BATCH_SIZE = 512         # mini-batch大小
    NEG_SAMPLES_PER_POS = 4  # 每个正样本配4个负样本


class NCFConfig:
    """Neural Collaborative Filtering 超参数"""
    EMBEDDING_DIM = 64       # Embedding维度（GMF侧翻倍=128）
    # GMF分支
    GMF_LAYERS = [128, 64]
    # MLP分支
    MLP_LAYERS = [256, 128, 64]
    # 融合层
    FUSION_LAYERS = [128, 64, 32, 16]

    LEARNING_RATE = 5e-4
    DROPOUT_RATE = 0.3
    EPOCHS = 30
    BATCH_SIZE = 512

    # 负采样
    NEGATIVE_SAMPLES = 6     # 每个正样本配6个负样本


class DeepFMConfig:
    """DeepFM 超参数"""
    EMBEDDING_DIM = 32       # 统一的embedding维度
    # Deep部分
    DEEP_LAYERS = [400, 256, 128]
    DROPOUT_RATE = 0.3
    # FM部分的一阶/二阶都在Embedding层自动实现

    LEARNING_RATE = 5e-4
    EPOCHS = 25
    BATCH_SIZE = 512


# ========== 评估配置 ==========
class EvalConfig:
    """离线评估参数"""
    TOP_K = [5, 10, 20, 50]  # 在不同K值下评估
    NEG_SAMPLE_TEST = 99     # 测试时每个正样本配99个负样本
                             # （面试考点：为什么测试要用更多的负样本？）


# ========== LightGBM 配置 ==========
class LightGBMConfig:
    """LightGBM LambdaRank 超参数"""
    NUM_LEAVES = 255
    MAX_DEPTH = 10
    LEARNING_RATE = 0.05
    NUM_ITERATIONS = 500
    MIN_DATA_IN_LEAF = 20
    FEATURE_FRACTION = 0.8
    BAGGING_FRACTION = 0.8
    BAGGING_FREQ = 5
    LAMBDA_L1 = 0.1
    LAMBDA_L2 = 1.0
    EARLY_STOPPING_ROUNDS = 50
