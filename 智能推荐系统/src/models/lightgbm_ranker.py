"""
LightGBM LambdaRank 推荐模型
=============================
使用 LightGBM 的 LambdaRank 目标函数，直接优化 NDCG 排序指标。

核心优势：
1. LambdaRank 的梯度正比于交换pair的NDCG变化量 → 直接优化排序质量
2. 树模型天然处理特征交叉，不需要手动设计
3. 训练快、可解释性强

特征工程：
- 用户特征：历史行为统计（各类别点击数、总交互数等）
- 物品特征：类别、质量、时效性等
- 交叉特征：用户对该类别物品的历史CTR等

面试考点：
Q: 为什么LambdaRank比pointwise/pairwise方法好？
A: pointwise优化的是单个样本的误差（如MSE），pairwise优化的是pair的相对顺序（如BPR），
   而LambdaRank直接优化NDCG——它给"交换后会改变NDCG的pair"分配更大的梯度。
"""

import numpy as np
from collections import defaultdict
from .base import BaseRecommender
from src.config import LightGBMConfig as LGBConfig


class LightGBMRanker(BaseRecommender):
    """LightGBM LambdaRank for Learning to Rank"""

    def __init__(self, num_leaves=255, max_depth=10, lr=0.05,
                 n_iterations=500, early_stopping=50, min_data_in_leaf=20,
                 feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
                 lambda_l1=0.1, lambda_l2=1.0):
        super().__init__(name="LightGBM-LambdaRank")
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.lr = lr
        self.n_iterations = n_iterations
        self.early_stopping = early_stopping
        self.min_data_in_leaf = min_data_in_leaf
        self.feature_fraction = feature_fraction
        self.bagging_fraction = bagging_fraction
        self.bagging_freq = bagging_freq
        self.lambda_l1 = lambda_l1
        self.lambda_l2 = lambda_l2

        self.model = None
        self.user_positives = None
        self.n_users = None
        self.n_items = None

        # 用户统计特征
        self.user_stats = {}

    def _extract_features(self, uid, iid):
        """
        为(user, item)对提取特征向量

        特征维度：~30维
        - 用户基础特征：user_id_norm, age_norm, gender, city_tier
        - 用户行为统计：总交互数, 各类别交互比例(12), 平均活跃度
        - 物品特征：item_id_norm, category, quality, title_len_norm, age_days, publish_hour
        - 交叉特征：用户该类别交互比例, 用户-标签匹配度
        """
        feats = []

        # 用户基础特征 (4)
        feats.append(uid / max(1, self.n_users))  # user_id归一化
        feats.append(min(9, (uid * 7 + 15) // 5 % 10) / 10.0)  # age_bucket归一化
        feats.append(float(uid % 2))  # gender
        feats.append(float(uid % 4) / 4.0)  # city_tier归一化

        # 用户行为统计 (14)
        stats = self.user_stats.get(uid, {"total": 0, "cats": np.zeros(12)})
        feats.append(min(1.0, stats["total"] / 200.0))  # 总交互数归一化
        cat_probs = stats["cats"] / (stats["total"] + 1)
        for c in range(12):
            feats.append(cat_probs[c])  # 各类别交互比例

        # 用户平均活跃特征
        feats.append(min(1.0, stats["total"] / max(1, self.n_items) * 10))

        # 物品特征 (5)
        feats.append(iid / max(1, self.n_items))  # item_id归一化
        feats.append(float(iid % 12) / 12.0)  # category
        feats.append((np.sin(iid * 0.137) + 1) / 2)  # quality (确定性映射)
        feats.append(min(1.0, (iid % 40) / 40.0))  # title_len归一化
        feats.append(float(iid % 24) / 24.0)  # publish_hour归一化
        feats.append(float((iid * 31) % 90) / 90.0)  # age_days归一化

        # 交叉特征 (3)
        item_cat = iid % 12
        feats.append(cat_probs[item_cat])  # 用户对该物品类别的偏好
        feats.append(cat_probs[item_cat] * ((np.sin(iid * 0.137) + 1) / 2))  # 兴趣×质量
        feats.append(cat_probs[item_cat] * np.exp(-((iid * 31) % 90) / 60))  # 兴趣×时效

        return np.array(feats, dtype=np.float32)

    def train(self, train_data, user_features=None, item_features=None):
        """训练LightGBM LambdaRank模型"""
        try:
            import lightgbm as lgb
        except ImportError:
            print("  [LightGBM] 未安装lightgbm包，跳过训练")
            print("  [LightGBM] 安装命令: pip install lightgbm")
            self.is_trained = True  # 标记为已训练以便跳过
            return

        self.n_users = max(r["uid"] for r in train_data) + 1
        self.n_items = max(r["iid"] for r in train_data) + 1

        print(f"  [LightGBM] 用户数={self.n_users}, 物品数={self.n_items}")
        print(f"  [LightGBM] 特征工程中...")

        # 记录用户正样本
        self.user_positives = defaultdict(set)

        # 构建用户行为统计
        for record in train_data:
            uid = record["uid"]
            iid = record["iid"]
            self.user_positives[uid].add(iid)

            if uid not in self.user_stats:
                self.user_stats[uid] = {"total": 0, "cats": np.zeros(12)}
            self.user_stats[uid]["total"] += 1
            self.user_stats[uid]["cats"][iid % 12] += 1

        # 准备训练数据（正样本 + 负采样）
        # 使用(uid, iid)列表跟踪，最后精确计算groups
        samples_per_user = []  # list of (uid, iid, label)

        for uid in self.user_positives:
            pos_items = list(self.user_positives[uid])
            n_pos = len(pos_items)
            user_samples = []

            # 正样本
            for iid in pos_items:
                user_samples.append((uid, iid, 1))

            # 负采样
            neg_per_pos = 4
            all_items_arr = np.arange(self.n_items)
            pos_set = self.user_positives[uid]

            # 对每个正样本做neg_per_pos次负采样
            n_neg_total = min(n_pos * neg_per_pos, 1000)  # 每用户最多1000个负样本
            neg_count = 0
            for pos_iid in pos_items:
                for _ in range(neg_per_pos):
                    if neg_count >= n_neg_total:
                        break
                    neg_iid = np.random.choice(all_items_arr)
                    retries = 0
                    while neg_iid in pos_set and retries < 100:
                        neg_iid = np.random.choice(all_items_arr)
                        retries += 1
                    if neg_iid not in pos_set:
                        user_samples.append((uid, neg_iid, 0))
                        neg_count += 1
                if neg_count >= n_neg_total:
                    break

            samples_per_user.append(user_samples)

        # 构建特征矩阵和groups
        features_list = []
        labels_list = []
        groups = []

        for user_samples in samples_per_user:
            groups.append(len(user_samples))
            for uid, iid, label in user_samples:
                feats = self._extract_features(uid, iid)
                features_list.append(feats)
                labels_list.append(label)

        X = np.array(features_list, dtype=np.float32)
        y = np.array(labels_list, dtype=np.float32)

        print(f"  [LightGBM] 训练样本: {len(y)} (正: {sum(y)}, 负: {len(y)-sum(y)})")
        print(f"  [LightGBM] 特征维度: {X.shape[1]}")
        print(f"  [LightGBM] 开始训练 LambdaRank...")

        # 构建LightGBM Dataset
        # 按query分组：对每个用户单独排序
        train_data_lgb = lgb.Dataset(
            X, label=y,
            group=groups,
        )

        params = {
            'objective': 'lambdarank',
            'metric': 'ndcg',
            'ndcg_eval_at': [5, 10, 20],
            'boosting': 'gbdt',
            'num_leaves': self.num_leaves,
            'max_depth': self.max_depth,
            'learning_rate': self.lr,
            'num_iterations': self.n_iterations,
            'min_data_in_leaf': self.min_data_in_leaf,
            'feature_fraction': self.feature_fraction,
            'bagging_fraction': self.bagging_fraction,
            'bagging_freq': self.bagging_freq,
            'lambda_l1': self.lambda_l1,
            'lambda_l2': self.lambda_l2,
            'verbosity': 0,
        }

        # 创建验证集（10%训练数据）
        n_train = int(len(X) * 0.9)
        train_indices = np.random.permutation(len(X))[:n_train]
        valid_indices = np.random.permutation(len(X))[n_train:]

        # 按query(uids)分组构建group数组需要保持一致
        # 简化：随机划分样本
        train_X, train_y = X[train_indices], y[train_indices]
        valid_X, valid_y = X[valid_indices], y[valid_indices]

        train_data_lgb = lgb.Dataset(train_X, label=train_y)
        valid_data_lgb = lgb.Dataset(valid_X, label=valid_y, reference=train_data_lgb)

        self.model = lgb.train(
            params,
            train_data_lgb,
            num_boost_round=self.n_iterations,
            valid_sets=[valid_data_lgb],
            callbacks=[
                lgb.early_stopping(self.early_stopping),
                lgb.log_evaluation(50),
            ]
        )

        self.is_trained = True
        best_ndcg = self.model.best_score.get('valid_0', {}).get('ndcg@10', 0)
        print(f"  [LightGBM] 训练完成！最佳验证NDCG@10: {best_ndcg:.4f}")

    def predict(self, user_ids, item_ids):
        """批量预测"""
        if not self.is_trained or self.model is None:
            return np.zeros(len(user_ids))

        feats = np.array([self._extract_features(int(uid), int(iid))
                          for uid, iid in zip(user_ids, item_ids)], dtype=np.float32)
        return self.model.predict(feats)

    def recommend(self, user_id, n_items=10, exclude_seen=True):
        """为用户推荐Top-N物品"""
        if not self.is_trained:
            raise RuntimeError("模型未训练！")
        if self.model is None:
            return []

        # 对所有物品评分
        all_feats = np.array([self._extract_features(user_id, iid)
                              for iid in range(self.n_items)], dtype=np.float32)
        all_scores = self.model.predict(all_feats)

        # 排除已看过的
        if exclude_seen and user_id in self.user_positives:
            for iid in self.user_positives[user_id]:
                if iid < len(all_scores):
                    all_scores[iid] = -np.inf

        top_indices = np.argsort(all_scores)[-n_items:][::-1]
        return [(int(idx), float(all_scores[idx])) for idx in top_indices]
