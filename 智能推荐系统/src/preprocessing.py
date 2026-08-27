"""
数据预处理与特征工程
====================
面试核心考点：
1. 为什么要做特征归一化？梯度下降收敛更快（等高线从椭圆变圆形）
2. 为什么推荐系统的数据划分不能用random shuffle？因为有时序性，需要按时间切分
3. 负采样的目的是什么？解决正负样本极度不均衡 + 降低计算量
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from scipy.sparse import csr_matrix
from collections import defaultdict
from src.config import DataConfig as DC


class RecommendationPreprocessor:
    """推荐系统数据预处理器"""

    def __init__(self):
        self.user_encoder = LabelEncoder()
        self.item_encoder = LabelEncoder()
        self.scaler = StandardScaler()

        # 保存映射关系以便推理时使用
        self.user_id_map = {}
        self.item_id_map = {}
        self.reverse_user_map = {}
        self.reverse_item_map = {}

    def fit_transform(self, users_df, items_df, interactions_df):
        """
        完整的数据预处理流程

        Args:
            users_df: 用户画像DataFrame
            items_df: 文章画像DataFrame
            interactions_df: 交互记录DataFrame

        Returns:
            train_data, val_data, test_data: 划分后的数据集（均为dict）
        """
        print("=" * 50)
        print("数据预处理与特征工程...")
        print("=" * 50)

        # ---- Step 1: 重编码ID（确保ID连续，便于Embedding层索引） ----
        print("[1/5] ID重编码...")
        self._encode_ids(interactions_df)

        # ---- Step 2: 构建用户特征矩阵 ----
        print("[2/5] 构建用户特征...")
        user_features = self._build_user_features(users_df)

        # ---- Step 3: 构建物品特征矩阵 ----
        print("[3/5] 构建物品特征...")
        item_features = self._build_item_features(items_df)

        # ---- Step 3.5: 构建物品类别映射（关键！模型需要真实类别） ----
        item_categories, item_tags_list = self._build_item_mappings(items_df)

        # ---- Step 4: 构建交互矩阵 ----
        print("[4/5] 构建交互矩阵...")
        interaction_matrix = self._build_interaction_matrix(interactions_df)

        # ---- Step 5: 数据切分（时间序列切分，非随机） ----
        print("[5/5] 数据切分（时序切分）...")
        train, val, test = self._time_aware_split(interactions_df)

        result = {
            "train": train,
            "val": val,
            "test": test,
            "user_features": user_features,
            "item_features": item_features,
            "interaction_matrix": interaction_matrix,
            "n_users": len(self.user_id_map),
            "n_items": len(self.item_id_map),
            "item_categories": item_categories,   # 编码后item_id → 真实category
            "item_tags_list": item_tags_list,     # 编码后item_id → 真实tags列表
        }

        print(f"\n预处理完成!")
        print(f"  有效用户数: {result['n_users']}")
        print(f"  有效文章数: {result['n_items']}")
        print(f"  训练集: {len(train)} 条交互")
        print(f"  验证集: {len(val)} 条交互")
        print(f"  测试集: {len(test)} 条交互")

        return result

    def _encode_ids(self, df):
        """将原始ID映射为0-based连续整数（Embedding层要求）"""
        unique_users = df["user_id"].unique()
        unique_items = df["item_id"].unique()

        for idx, uid in enumerate(unique_users):
            self.user_id_map[uid] = idx
            self.reverse_user_map[idx] = uid

        for idx, iid in enumerate(unique_items):
            self.item_id_map[iid] = idx
            self.reverse_item_map[idx] = iid

    def _build_user_features(self, users_df):
        """
        构建用户特征矩阵

        特征处理策略：
        - 数值特征：标准化（StandardScaler）
        - 类别特征：One-Hot编码
        - 高维稀疏特征（兴趣向量）：保持原始稠密表示
        """
        features = {}

        # 数值特征标准化
        numeric_cols = ["age", "active_days"]
        numeric_data = users_df[numeric_cols].fillna(0).values.astype(np.float32)
        numeric_data = self.scaler.fit_transform(numeric_data)
        features["numeric"] = numeric_data

        # 性别 → One-Hot
        gender = (users_df["gender"] == "M").values.astype(np.float32)
        features["gender_m"] = gender.reshape(-1, 1)
        features["gender_f"] = (1 - gender).reshape(-1, 1)

        # 城市等级 → One-Hot
        for tier in [1, 2, 3, 4]:
            features[f"city_{tier}"] = (users_df["city_tier"] == tier).values.astype(
                np.float32
            ).reshape(-1, 1)

        # 拼接所有特征
        feature_list = [
            features["numeric"],
            features["gender_m"],
            features["gender_f"],
        ] + [features[f"city_{t}"] for t in [1, 2, 3, 4]]

        features["full"] = np.hstack(feature_list).astype(np.float32)
        features["dim"] = features["full"].shape[1]

        return features

    def _build_item_features(self, items_df):
        """构建物品特征矩阵"""
        features = {}

        # 来源质量
        features["quality"] = items_df["source_quality"].values.astype(np.float32).reshape(-1, 1)

        # 标题长度（归一化到[0,1]）
        title_len = items_df["title_len"].values.astype(np.float32)
        title_len = (title_len - title_len.min()) / (title_len.max() - title_len.min() + 1e-8)
        features["title_len"] = title_len.reshape(-1, 1)

        # 类别 → One-Hot
        category_onehot = np.zeros((len(items_df), DC.N_CATEGORIES), dtype=np.float32)
        for i, cat in enumerate(items_df["category"].values):
            category_onehot[i, int(cat)] = 1.0
        features["category"] = category_onehot

        # 点击率特征（给一个随机初始值，模拟历史统计）
        features["historical_ctr"] = np.random.beta(2, 20, len(items_df)).astype(np.float32).reshape(-1, 1)

        # 拼接
        feature_list = [
            features["quality"],
            features["title_len"],
            features["category"],
            features["historical_ctr"],
        ]
        features["full"] = np.hstack(feature_list).astype(np.float32)
        features["dim"] = features["full"].shape[1]

        return features

    def _build_item_features_with_categories(self, items_df, item_categories):
        """将类别映射注入item_features"""
        features = self._build_item_features(items_df)
        features["item_categories"] = item_categories  # 编码后iid → 真实category
        return features

    def _build_item_mappings(self, items_df):
        """构建编码后item_id → 真实类别/标签的映射

        这是关键修复！之前所有模型都使用 iid % 12 作为类别，
        但这与实际数据生成时使用的类别完全不匹配。
        """
        n_items = len(self.item_id_map)
        item_categories = np.zeros(n_items, dtype=np.int32)
        item_tags_list = [set() for _ in range(n_items)]

        # 原始item_id → item数据
        orig_items = {}
        for _, row in items_df.iterrows():
            orig_items[row["item_id"]] = {
                "category": int(row["category"]),
                "tags": set(row["tags"]) if isinstance(row["tags"], list) else set(),
            }

        # 映射到编码后ID
        for orig_iid, new_iid in self.item_id_map.items():
            if orig_iid in orig_items:
                item_categories[new_iid] = orig_items[orig_iid]["category"]
                item_tags_list[new_iid] = orig_items[orig_iid]["tags"]
            else:
                # fallback
                item_categories[new_iid] = new_iid % 12
                item_tags_list[new_iid] = set()

        print(f"  [映射] 物品类别映射完成，覆盖 {n_items} 个物品")
        self._item_cat_cache = item_categories
        return item_categories, item_tags_list

    def _build_interaction_matrix(self, df):
        """
        构建用户-物品交互矩阵（稀疏矩阵）

        用于协同过滤算法。CSR格式适合行切片（按用户查询）。
        """
        users = [self.user_id_map[uid] for uid in df["user_id"]]
        items = [self.item_id_map[iid] for iid in df["item_id"]]
        values = np.ones(len(users), dtype=np.float32)  # 隐式反馈，都是1

        matrix = csr_matrix(
            (values, (users, items)),
            shape=(len(self.user_id_map), len(self.item_id_map)),
        )
        return matrix

    def _time_aware_split(self, df):
        """
        按时序切分数据（而非随机打乱）

        为什么？推荐系统是时序预测问题：用历史行为预测未来行为。
        随机打乱会导致「用未来数据预测过去」的数据泄露（data leakage）。
        这是面试中的高频考点！

        策略：按每个用户的行为时间排序，前80%为训练，后20%为验证+测试
        """
        df = df.copy()
        df["uid"] = df["user_id"].map(self.user_id_map)
        df["iid"] = df["item_id"].map(self.item_id_map)
        df = df.sort_values("timestamp")

        # 查找原始item数据以注入类别信息
        train_data, val_data, test_data = [], [], []

        # 按用户分组，确保每个用户的训练/测试在时间上有先后
        for uid, group in df.groupby("uid"):
            group = group.sort_values("timestamp")
            n = len(group)

            if n < 3:
                # 交互太少，全放训练集
                records = group.to_dict("records")
                self._add_category_to_records(records)
                train_data.extend(records)
                continue

            train_end = int(n * DC.TRAIN_RATIO)
            val_end = train_end + int(n * DC.VAL_RATIO)

            train_records = group.iloc[:train_end].to_dict("records")
            val_records = group.iloc[train_end:val_end].to_dict("records")
            test_records = group.iloc[val_end:].to_dict("records")

            self._add_category_to_records(train_records)
            self._add_category_to_records(val_records)
            self._add_category_to_records(test_records)

            train_data.extend(train_records)
            val_data.extend(val_records)
            test_data.extend(test_records)

        return train_data, val_data, test_data

    def _add_category_to_records(self, records):
        """为每条记录添加真实类别信息"""
        if not hasattr(self, '_item_cat_cache'):
            return
        for r in records:
            iid = r.get("iid", -1)
            if iid >= 0 and iid < len(self._item_cat_cache):
                r["category"] = int(self._item_cat_cache[iid])
            else:
                r["category"] = iid % 12  # fallback


def negative_sampling(train_data, n_users, n_items, neg_ratio=4):
    """
    负采样函数

    为每个正样本生成neg_ratio个负样本。
    为什么需要负采样？
    1. 隐式反馈只有正样本（点击=1），模型需要负样本才能学会区分
    2. 采样而非用全部未交互物品，降低计算复杂度
    3. 面试常问：为什么要控制正负比例？极端不均衡会导致模型偏向预测「不点击」

    采样策略：均匀负采样（uniform negative sampling）
    进阶策略（面试加分）：流行度负采样（热门但未交互的物品是更硬的负样本）
    """
    # 收集每个用户的已交互物品集合
    user_positives = defaultdict(set)
    for record in train_data:
        user_positives[record["uid"]].add(record["iid"])

    negative_samples = []
    items_pool = np.arange(n_items)

    for record in train_data:
        uid = record["uid"]
        pos_set = user_positives[uid]

        # 高效采样：随机采样 + 过滤已交互物品
        neg_candidates = np.random.choice(items_pool, size=neg_ratio * 3, replace=False)
        neg_items = [i for i in neg_candidates if i not in pos_set][:neg_ratio]

        for niid in neg_items:
            negative_samples.append({
                "uid": uid,
                "iid": niid,
                "label": 0,        # 负样本标签=0
            })

    return negative_samples


if __name__ == "__main__":
    from src.data_generator import NewsDataGenerator

    gen = NewsDataGenerator()
    users, items, interactions = gen.generate()

    preprocessor = RecommendationPreprocessor()
    data = preprocessor.fit_transform(users, items, interactions)
    print("\n数据结构:")
    for k, v in data.items():
        if isinstance(v, dict):
            print(f"  {k}: dict with keys {list(v.keys())}")
        elif hasattr(v, "shape"):
            print(f"  {k}: shape {v.shape}")
        else:
            print(f"  {k}: {type(v).__name__}")
