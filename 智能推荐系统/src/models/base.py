"""
推荐模型基类
============
定义统一的接口规范，所有模型必须实现 train(), predict(), recommend() 三个方法。

面试体现的设计思维：
- 面向接口编程（Program to Interface），方便做模型对比实验
- 策略模式（Strategy Pattern）：不同算法可互换
"""

from abc import ABC, abstractmethod
from collections import defaultdict
import numpy as np


class BaseRecommender(ABC):
    """所有推荐模型的抽象基类"""

    def __init__(self, name="BaseModel"):
        self.name = name
        self.is_trained = False

    @abstractmethod
    def train(self, train_data, user_features=None, item_features=None):
        """训练模型

        Args:
            train_data: 训练数据（格式由具体模型决定）
            user_features: 用户特征矩阵
            item_features: 物品特征矩阵
        """
        pass

    @abstractmethod
    def predict(self, user_ids, item_ids):
        """预测用户对物品的偏好分数

        Args:
            user_ids: list/array of user indices
            item_ids: list/array of item indices

        Returns:
            scores: 预测分数数组
        """
        pass

    @abstractmethod
    def recommend(self, user_id, n_items=10, exclude_seen=True):
        """为用户生成Top-N推荐列表

        Args:
            user_id: 目标用户
            n_items: 推荐数量
            exclude_seen: 是否排除已交互物品

        Returns:
            list of (item_id, score) tuples
        """
        pass

    def evaluate_hit_rate(self, test_data, k=10):
        """Hit Rate @ K（命中率）

        HR@K = (测试集中至少命中1个推荐物品的用户数) / (总用户数)

        衡量：模型推荐的K个物品中，是否包含了用户真正交互的物品。
        用于评估模型能否「猜中」用户的兴趣。
        """
        hits = 0
        total = 0

        # 按用户组织测试数据
        user_test_items = {}
        for record in test_data:
            uid = record["uid"]
            if uid not in user_test_items:
                user_test_items[uid] = []
            user_test_items[uid].append(record["iid"])

        for uid, test_items in user_test_items.items():
            recs = self.recommend(uid, n_items=k)
            rec_items = set(r[0] for r in recs)
            if rec_items & set(test_items):
                hits += 1
            total += 1

        return hits / total if total > 0 else 0.0

    def evaluate_ndcg(self, test_data, k=10):
        """
        NDCG @ K（归一化折损累计增益）

        NDCG = DCG / IDCG

        不仅关心「是否命中」，更关心命中的物品排在什么位置。
        排在前面的物品命中了，得分更高。
        面试常问：为什么推荐系统更看重NDCG而非Precision？
        答：推荐列表是排好序的，用户通常只看前几条，所以排序质量很重要。
        """
        dcg_sum = 0.0
        idcg_sum = 0.0
        total = 0

        user_test_items = {}
        for record in test_data:
            uid = record["uid"]
            if uid not in user_test_items:
                user_test_items[uid] = defaultdict(int)
            # 隐式反馈场景使用二元相关性（有交互=1），而非dwell_time原始值
            # 原因：dwell_time值域过大(exp分布可到100+)，2^100会导致数值溢出
            user_test_items[uid][record["iid"]] = 1

        for uid, test_relevance in user_test_items.items():
            recs = self.recommend(uid, n_items=k)
            rec_items = [r[0] for r in recs]

            # DCG: 实际推荐的折扣累计增益
            dcg = 0.0
            for rank, iid in enumerate(rec_items, start=1):
                rel = test_relevance.get(iid, 0)
                # 折损: 位置越靠后，贡献越小（log折损）
                dcg += (2 ** rel - 1) / np.log2(rank + 1)

            # IDCG: 理想排序下的最大DCG
            ideal_rels = sorted(test_relevance.values(), reverse=True)[:k]
            idcg = 0.0
            for rank, rel in enumerate(ideal_rels, start=1):
                idcg += (2 ** rel - 1) / np.log2(rank + 1)

            dcg_sum += dcg
            idcg_sum += idcg
            total += 1

        ndcg = dcg_sum / idcg_sum if idcg_sum > 0 else 0.0
        return ndcg

    def evaluate_mrr(self, test_data, k=10):
        """
        MRR @ K（平均倒数排名）

        MRR = (1/|users|) * sum(1/rank_of_first_hit)

        衡量第一个命中的物品在推荐列表中的位置。
        适合评估「用户只想找到一个相关物品」的场景。
        """
        rr_sum = 0.0
        total = 0

        user_test_items = {}
        for record in test_data:
            uid = record["uid"]
            if uid not in user_test_items:
                user_test_items[uid] = set()
            user_test_items[uid].add(record["iid"])

        for uid, test_items in user_test_items.items():
            recs = self.recommend(uid, n_items=k)
            for rank, (iid, _) in enumerate(recs, start=1):
                if iid in test_items:
                    rr_sum += 1.0 / rank
                    break
            total += 1

        return rr_sum / total if total > 0 else 0.0
