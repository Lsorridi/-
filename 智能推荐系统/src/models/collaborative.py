"""
协同过滤 (Collaborative Filtering)
===================================
实现 UserCF（基于用户的协同过滤）和 ItemCF（基于物品的协同过滤）。

核心思想：「物以类聚，人以群分」
- UserCF: 找到与你相似的用户，推荐他们喜欢但你还没看过的物品
- ItemCF: 找到与你喜欢过的物品相似的物品，推荐给你

面试常问：
Q: UserCF vs ItemCF 各自的适用场景？
A: UserCF适用于用户数<物品数的场景（新闻推荐），ItemCF适用于物品数<用户数的场景（电商）。
   UserCF更善于挖掘新兴趣（因为参考了相似用户的多样化偏好），
   ItemCF的推荐结果可解释性更强（「因为你看了A，推荐类似的B」）。

Q: 为什么工业界更常用ItemCF？
A: 1) 用户兴趣变化快，物品相似度相对稳定；2) 可离线计算物品相似度表，在线服务只需查表
   3) 可解释性强，用户体验更好
"""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
from .base import BaseRecommender


class UserCF(BaseRecommender):
    """
    User-Based Collaborative Filtering

    算法流程：
    1. 构建用户-物品交互矩阵
    2. 计算用户间相似度（余弦相似度）
    3. 对于目标用户，找到Top-K相似用户
    4. 聚合相似用户喜欢的物品，按权重排序推荐

    时间复杂度：O(N_users^2 * N_items) —— 不适合用户量大的场景
    空间复杂度：O(N_users^2) 存储相似度矩阵
    """

    def __init__(self, k_neighbors=50):
        super().__init__(name="UserCF")
        self.K = k_neighbors
        self.user_sim_matrix = None
        self.interaction_matrix = None
        self.user_items = None  # 每个用户交互过的物品

    def train(self, train_data, user_features=None, item_features=None):
        """训练：构建用户相似度矩阵"""
        # 构建交互矩阵
        users, items, values = [], [], []
        for record in train_data:
            users.append(record["uid"])
            items.append(record["iid"])
            values.append(1.0)

        n_users = max(users) + 1
        n_items = max(items) + 1

        self.interaction_matrix = csr_matrix(
            (values, (users, items)), shape=(n_users, n_items)
        )

        # 记录每个用户交互的物品
        self.user_items = defaultdict(set)
        for u, i in zip(users, items):
            self.user_items[u].add(i)

        # 计算用户相似度（余弦相似度）
        # 注意：稀疏矩阵计算，实际工业场景会用近似近邻搜索（ANN）
        print(f"  [UserCF] 计算 {n_users} 个用户的相似度矩阵...")
        self.user_sim_matrix = cosine_similarity(self.interaction_matrix, dense_output=False)

        # 对每个用户只保留Top-K相似用户（减少计算量）
        # 注意：csr_matrix的cosine_similarity返回的也是csr_matrix
        self.is_trained = True
        print(f"  [UserCF] 训练完成！")

    def predict(self, user_ids, item_ids):
        """预测用户对物品的兴趣分数"""
        if not self.is_trained:
            raise RuntimeError("模型未训练！")

        scores = []
        for uid, iid in zip(user_ids, item_ids):
            # 聚合相似用户的反馈
            score = 0.0
            sim_sum = 0.0

            # 找到与该物品有过交互的相似用户
            interacted_users = np.where(
                self.interaction_matrix[:, iid].toarray().flatten() > 0
            )[0]

            for other_uid in interacted_users:
                sim = self.user_sim_matrix[uid, other_uid]
                if sim > 0:
                    score += sim
                    sim_sum += abs(sim)

            scores.append(score / (sim_sum + 1e-8))

        return np.array(scores)

    def recommend(self, user_id, n_items=10, exclude_seen=True):
        """为用户生成Top-N推荐"""
        if not self.is_trained:
            raise RuntimeError("模型未训练！")

        # 获取Top-K相似用户
        user_sim_vec = self.user_sim_matrix[user_id].toarray().flatten()
        # 排除自己
        user_sim_vec[user_id] = 0

        # 取K个最相似用户
        sim_indices = np.argsort(user_sim_vec)[-self.K:]

        # 聚合这些用户喜欢的物品
        item_scores = defaultdict(float)
        for other_uid in sim_indices:
            sim = user_sim_vec[other_uid]
            if sim <= 0:
                continue
            for iid in self.user_items[other_uid]:
                item_scores[iid] += sim  # 相似度加权

        # 排除已看过的
        if exclude_seen:
            for iid in self.user_items[user_id]:
                item_scores.pop(iid, None)

        # 排序返回Top-N
        sorted_items = sorted(item_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:n_items]


class ItemCF(BaseRecommender):
    """
    Item-Based Collaborative Filtering

    算法流程：
    1. 构建物品-用户交互矩阵（UserCF矩阵的转置）
    2. 计算物品间相似度
    3. 对于目标用户，聚合其历史交互物品的相似物品

    优势：物品相似度可以离线计算并缓存，工业界主流选择
    """

    def __init__(self, k_neighbors=50):
        super().__init__(name="ItemCF")
        self.K = k_neighbors
        self.item_sim_matrix = None
        self.user_items = None
        self.all_items = None

    def train(self, train_data, user_features=None, item_features=None):
        """训练：构建物品相似度矩阵"""
        users, items, values = [], [], []
        for record in train_data:
            users.append(record["uid"])
            items.append(record["iid"])
            values.append(1.0)

        n_users = max(users) + 1
        n_items = max(items) + 1
        self.all_items = list(range(n_items))

        # 物品-用户矩阵（转置）
        item_user_matrix = csr_matrix(
            (values, (items, users)), shape=(n_items, n_users)
        )

        # 记录每个用户交互的物品
        self.user_items = defaultdict(set)
        for u, i in zip(users, items):
            self.user_items[u].add(i)

        # 计算物品相似度
        print(f"  [ItemCF] 计算 {n_items} 个物品的相似度矩阵...")
        self.item_sim_matrix = cosine_similarity(item_user_matrix, dense_output=False)
        self.is_trained = True
        print(f"  [ItemCF] 训练完成！")

    def predict(self, user_ids, item_ids):
        """预测用户对物品的兴趣分数"""
        if not self.is_trained:
            raise RuntimeError("模型未训练！")

        scores = []
        for uid, iid in zip(user_ids, item_ids):
            # 用户对该物品的兴趣 = sum(用户历史物品与该物品的相似度)
            score = 0.0
            user_items = self.user_items.get(uid, set())

            for hist_iid in user_items:
                score += self.item_sim_matrix[iid, hist_iid]

            scores.append(score / (len(user_items) + 1e-8))

        return np.array(scores)

    def recommend(self, user_id, n_items=10, exclude_seen=True):
        """为用户生成Top-N推荐

        核心公式：score(i) = Σ_{j∈history(u)} sim(i, j)
        对所有候选物品计算与用户历史物品的累计相似度。
        使用向量化操作替代逐物品循环，大幅提升候选池覆盖。
        """
        if not self.is_trained:
            raise RuntimeError("模型未训练！")

        hist_items = list(self.user_items.get(user_id, set()))
        if not hist_items:
            return []

        # 向量化：取所有历史物品的相似度行，沿axis=0求和
        # sim_subset shape: (len(hist_items), n_items) — 稀疏矩阵切片
        sim_subset = self.item_sim_matrix[hist_items]  # 稀疏矩阵索引，返回稀疏矩阵
        item_scores = np.asarray(sim_subset.sum(axis=0)).flatten()

        # 排除自身（历史物品不得分）
        for hist_iid in hist_items:
            if hist_iid < len(item_scores):
                item_scores[hist_iid] = 0.0

        # 排除已看过的
        if exclude_seen:
            for iid in hist_items:
                if iid < len(item_scores):
                    item_scores[iid] = -np.inf

        # Top-N
        top_indices = np.argsort(item_scores)[-n_items:][::-1]
        return [(int(idx), float(item_scores[idx])) for idx in top_indices
                if item_scores[idx] > 0] or [(int(idx), float(item_scores[idx]))
                for idx in top_indices]
