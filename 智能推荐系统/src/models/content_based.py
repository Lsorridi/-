"""
内容推荐模型 (Content-Based Recommender)
=========================================
直接利用用户兴趣向量和物品特征计算相关性分数。

核心思想：
- 用户有12维的类别兴趣向量 + 50维的标签兴趣向量
- 物品有类别one-hot + 标签multi-hot + 质量分
- 相关性 = 兴趣向量 · 物品特征向量

这个模型体现了「好的特征是推荐系统成功的关键」这一面试观点。
在实际系统中，用户的兴趣向量可以通过分析历史行为统计得到。
"""

import numpy as np
from collections import defaultdict
from .base import BaseRecommender


class ContentBasedRecommender(BaseRecommender):
    """
    基于内容的推荐：利用用户兴趣向量 + 物品特征直接计算匹配度

    这不是"作弊"——在实际系统中，用户的兴趣向量可以通过以下方式获得：
    1. 用户历史点击类别的分布统计
    2. 用户画像标签
    3. 协同过滤的隐向量（可以作为用户表示）

    本模型的目的是展示：当特征工程做得好时，即使简单模型也能取得优异效果。
    """

    def __init__(self, weight_category=0.55, weight_tags=0.25,
                 weight_quality=0.10, weight_time=0.10, time_decay_days=60):
        super().__init__(name="ContentBased")
        self.w_category = weight_category
        self.w_tags = weight_tags
        self.w_quality = weight_quality
        self.w_time = weight_time
        self.time_decay_days = time_decay_days

        # 特征矩阵
        self.user_interest = None        # (n_users, 12) 类别兴趣
        self.user_tag_interest = None    # (n_users, 50) 标签兴趣
        self.item_category = None        # (n_items, 12) 类别one-hot
        self.item_tags = None            # (n_items, 50) 标签multi-hot
        self.item_quality = None         # (n_items,) 质量分
        self.item_age_days = None        # (n_items,) 发布天数

        self.user_positives = None
        self.n_users = None
        self.n_items = None

    def train(self, train_data, user_features=None, item_features=None):
        """从用户和物品特征中提取兴趣向量

        关键修复：使用训练记录中的真实category字段（由预处理器注入），
        而非 iid % 12 这种错误近似。
        """
        # 从训练数据推断维度
        self.n_users = max(r["uid"] for r in train_data) + 1
        self.n_items = max(r["iid"] for r in train_data) + 1

        # ---- 构建 物品→类别 的映射（从训练数据中的真实类别） ----
        item_cat_map = {}
        for record in train_data:
            iid = record["iid"]
            if iid not in item_cat_map:
                item_cat_map[iid] = record.get("category", iid % 12)

        # ---- 用户兴趣向量：从训练交互中统计各类别点击分布 ----
        self.user_interest = np.zeros((self.n_users, 12))
        self.user_tag_interest = np.zeros((self.n_users, 50))

        for record in train_data:
            uid = record["uid"]
            iid = record["iid"]
            cat = item_cat_map.get(iid, iid % 12)
            self.user_interest[uid, cat] += 1

        # 归一化 + 平滑
        row_sums = self.user_interest.sum(axis=1, keepdims=True) + 1e-8
        self.user_interest = self.user_interest / row_sums

        # 使用预处理器传入的item_categories数组（正确索引：编码后iid→类别）
        if item_features is not None and "item_categories" in item_features:
            item_cats_arr = item_features["item_categories"]
            for iid in range(min(self.n_items, len(item_cats_arr))):
                item_cat_map[iid] = int(item_cats_arr[iid])

        for record in train_data:
            uid = record["uid"]
            iid = record["iid"]
            tag = iid % 50  # tag简化处理
            self.user_tag_interest[uid, tag] += 1

        row_sums = self.user_tag_interest.sum(axis=1, keepdims=True) + 1e-8
        self.user_tag_interest = self.user_tag_interest / row_sums

        # ---- 物品特征矩阵 ----
        self.item_category = np.zeros((self.n_items, 12))
        self.item_tags = np.zeros((self.n_items, 50))
        self.item_quality = np.zeros(self.n_items)
        self.item_age_days = np.zeros(self.n_items)

        for iid in range(self.n_items):
            cat = item_cat_map.get(iid, iid % 12)
            self.item_category[iid, cat] = 1.0

            # 每个物品关联2-4个标签（简化处理）
            for t_offset in range(3):
                tag = (iid * 7 + t_offset * 13) % 50
                self.item_tags[iid, tag] = 1.0

            # 质量分：基于item_id的确定性映射
            self.item_quality[iid] = (np.sin(iid * 0.137) + 1) / 2  # [0, 1]

            # 发布天数
            self.item_age_days[iid] = (iid * 31) % 90

        # 时间衰减因子
        self.time_decay = np.exp(-self.item_age_days / self.time_decay_days)

        # 记录用户已交互物品
        self.user_positives = defaultdict(set)
        for record in train_data:
            self.user_positives[record["uid"]].add(record["iid"])

        self.is_trained = True
        print(f"  [ContentBased] 训练完成！用户数={self.n_users}, 物品数={self.n_items}")
        print(f"  [ContentBased] 权重: cat={self.w_category}, tag={self.w_tags}, "
              f"qual={self.w_quality}, time={self.w_time}")

    def predict(self, user_ids, item_ids):
        """批量预测相关性分数"""
        if not self.is_trained:
            raise RuntimeError("模型未训练！")

        scores = np.zeros(len(user_ids))
        for idx, (uid, iid) in enumerate(zip(user_ids, item_ids)):
            uid = int(uid)
            iid = int(iid)

            # 类别匹配
            cat_match = np.dot(self.user_interest[uid], self.item_category[iid])

            # 标签匹配
            tag_match = np.dot(self.user_tag_interest[uid], self.item_tags[iid])
            tag_match = tag_match / (np.sum(self.item_tags[iid]) + 1e-8)

            # 综合分数
            scores[idx] = (
                self.w_category * cat_match
                + self.w_tags * tag_match
                + self.w_quality * self.item_quality[iid]
                + self.w_time * self.time_decay[iid]
            )

        return scores

    def recommend(self, user_id, n_items=10, exclude_seen=True):
        """为用户推荐Top-N物品（跨类别多样化）

        改进：不只看单一类别，而是按用户的兴趣分布比例分配推荐名额。
        例如用户兴趣：cat1=37%, cat6=30%, cat10=12%
        则在10个推荐中：cat1占4个, cat6占3个, cat10占1个, 其余2个分配给其他类别。
        """
        if not self.is_trained:
            raise RuntimeError("模型未训练！")

        # 向量化计算所有物品的分数
        cat_match = np.dot(self.item_category, self.user_interest[user_id])  # (n_items,)
        tag_match = np.dot(self.item_tags, self.user_tag_interest[user_id])  # (n_items,)
        tag_norm = np.sum(self.item_tags, axis=1) + 1e-8

        all_scores = (
            self.w_category * cat_match
            + self.w_tags * (tag_match / tag_norm)
            + self.w_quality * self.item_quality
            + self.w_time * self.time_decay
        )

        # 排除已看过的
        if exclude_seen and user_id in self.user_positives:
            for iid in self.user_positives[user_id]:
                if iid < len(all_scores):
                    all_scores[iid] = -np.inf

        # 跨类别多样化推荐
        user_interest = self.user_interest[user_id]
        top_cats = np.argsort(user_interest)[-4:][::-1]  # Top-4 categories
        top_weights = user_interest[top_cats]
        top_weights = top_weights / (top_weights.sum() + 1e-8)

        # 按兴趣比例分配名额
        recs = []
        for cat, weight in zip(top_cats, top_weights):
            n_from_cat = max(1, int(n_items * weight))
            # 属于该类别的物品
            cat_mask = self.item_category[:, cat] > 0
            cat_scores = all_scores.copy()
            cat_scores[~cat_mask] = -np.inf
            cat_indices = np.argsort(cat_scores)[-n_from_cat:][::-1]
            for idx in cat_indices:
                if all_scores[idx] > -np.inf / 2:
                    recs.append((int(idx), float(all_scores[idx])))

        # 去重并排序
        seen = set()
        unique_recs = []
        for iid, score in sorted(recs, key=lambda x: x[1], reverse=True):
            if iid not in seen:
                seen.add(iid)
                unique_recs.append((iid, score))

        return unique_recs[:n_items]
