"""
数据生成器 — 模拟新闻推荐场景
================================
生成合成数据集：用户画像、新闻文章、用户-文章交互记录。

设计思想（面试必问）：
- 用户的兴趣不是均匀分布的，而是集中在少数类别（幂律分布）
- 热门文章有更高的曝光概率（流行度偏差 —— selection bias）
- 用户的点击行为受「兴趣匹配度」和「文章质量」共同影响
- 引入时间特征模拟真实推荐场景中的时效性问题
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from src.config import DataConfig as DC


class NewsDataGenerator:
    """新闻推荐场景的数据生成器"""

    def __init__(self, seed=42):
        np.random.seed(seed)

    # ==================== 用户生成 ====================
    def _generate_users(self) -> pd.DataFrame:
        """生成用户画像

        每个用户有一个「兴趣向量」表示他对各类新闻的偏好程度。
        使用Dirichlet分布确保每个用户的兴趣集中在2-4个类别上。
        """
        users = []

        for uid in range(DC.N_USERS):
            # 用户对各类别的兴趣权重（Dirichlet分布 → 集中在1-2个类别）
            # alpha值很小 → 分布高度集中，每个用户只有1-3个强烈偏好类别
            interest = np.random.dirichlet(np.ones(DC.N_CATEGORIES) * 0.1)

            # 对部分标签也有偏好
            tag_interest = np.random.dirichlet(np.ones(DC.N_TAGS) * 0.2)

            user = {
                "user_id": uid,
                "age": np.random.randint(15, 65),
                "gender": np.random.choice(["M", "F"]),
                "city_tier": np.random.choice([1, 2, 3, 4], p=[0.15, 0.25, 0.35, 0.25]),
                "active_days": int(np.random.exponential(30) + 5),  # 指数分布，长尾
                "interest_vector": interest.tolist(),               # 各类别兴趣权重
                "tag_interest": tag_interest.tolist(),              # 各标签兴趣权重
            }
            users.append(user)

        return pd.DataFrame(users)

    # ==================== 文章生成 ====================
    def _generate_items(self) -> pd.DataFrame:
        """生成新闻文章

        每篇文章有：
        - 主类别（category）
        - 标签集合（tags，一篇文章可以有多个标签）
        - 质量分（source_quality）：模拟不同来源的质量差异
        - 发布时间：模拟时效性
        """
        categories = ["科技", "体育", "娱乐", "财经", "教育",
                      "健康", "军事", "国际", "社会", "汽车",
                      "房产", "游戏"]

        tags = [f"tag_{i}" for i in range(DC.N_TAGS)]

        items = []
        base_time = datetime(2024, 1, 1)

        for iid in range(DC.N_ITEMS):
            # 类别分布高度不均匀（幂律，少数类别占多数物品）
            cat_probs = np.random.pareto(3, DC.N_CATEGORIES)
            cat_probs = cat_probs / cat_probs.sum()
            category = np.random.choice(DC.N_CATEGORIES, p=cat_probs)

            # 标签：与类别有一定关联 + 随机
            n_tags = np.random.randint(1, 5)
            # 每个类别关联一些标签
            cat_related_tags = [category * 4 + i % DC.N_TAGS for i in range(4)]
            random_tags = list(np.random.choice(DC.N_TAGS, size=n_tags, replace=False))
            item_tags = list(set(cat_related_tags[:2] + random_tags[:n_tags]))

            # 发布时间（近期文章更集中，模拟时效性衰减）
            days_ago = int(np.random.exponential(30))  # 大部分在30天内
            publish_time = base_time + timedelta(days=np.random.randint(0, 180))

            item = {
                "item_id": iid,
                "category": category,
                "category_name": categories[category],
                "tags": item_tags,
                "title_len": np.random.randint(8, 40),          # 标题长度
                "source_quality": np.random.beta(2, 5),          # 质量分（Beta分布，右偏）
                "publish_hour": np.random.randint(0, 24),        # 发布时间段
                "publish_time": publish_time,
                "clickbait_score": np.random.beta(2, 3),         # 标题党程度
            }
            items.append(item)

        return pd.DataFrame(items)

    # ==================== 交互生成 ====================
    def _generate_interactions(self, users_df, items_df) -> pd.DataFrame:
        """生成用户-文章交互记录

        核心思路：用户点击某文章的概率 =
            f(用户兴趣匹配度, 文章质量, 文章热度偏差, 时间衰减, 随机噪声)

        这里模拟的是「隐式反馈」（点击行为），而非显式评分。
        面试考点：为什么工业界更多用隐式反馈而非显式评分？
        答：显式评分稀疏且存在选择偏差，隐式反馈（点击/播放/购买）数据量大且更能反映真实偏好。
        """
        interactions = []

        # 计算文章热度（幂律分布：少数文章非常热门）
        item_popularity = np.random.pareto(3, DC.N_ITEMS)
        item_popularity = item_popularity / item_popularity.sum()

        users = users_df.to_dict("records")
        items = items_df.to_dict("records")

        # 为每个用户生成交互
        for user in users:
            uid = user["user_id"]
            interest_vec = np.array(user["interest_vector"])
            tag_interest = np.array(user["tag_interest"])

            # 每个用户的活跃度不同（幂律：少数用户非常活跃）
            # 增加数据密度以提供更多训练信号
            n_interactions = int(np.random.pareto(2.5) * 100 + 60)
            n_interactions = min(n_interactions, DC.N_ITEMS // 2)

            # 选择候选文章：考虑热度偏差
            candidates = np.random.choice(
                DC.N_ITEMS,
                size=min(n_interactions * 5, DC.N_ITEMS),
                p=item_popularity,
                replace=False
            )

            scored_items = []
            for iid in candidates:
                item = items[iid]
                cat = item["category"]
                tags = item["tags"]

                # 兴趣匹配度：用户对该类别的兴趣 + 标签匹配
                category_match = interest_vec[cat]
                tag_match = np.mean([tag_interest[t] for t in tags]) if tags else 0

                interest_score = 0.6 * category_match + 0.4 * tag_match

                # 文章质量
                quality = item["source_quality"]

                # 时间衰减（越新的文章越容易被看到）
                days_ago = (datetime(2024, 7, 1) - item["publish_time"]).days
                time_decay = np.exp(-days_ago / 60)  # 半衰期约42天

                # 点击概率 = 兴趣为主 + 微弱噪声
                # 大幅提高兴趣信号权重以让模型可学到清晰的模式
                click_prob = (
                    0.80 * interest_score
                    + 0.08 * quality
                    + 0.08 * time_decay
                    + 0.04 * np.random.random()
                )
                scored_items.append((iid, click_prob))

            # 按概率排序，取top-N
            scored_items.sort(key=lambda x: x[1], reverse=True)
            chosen = scored_items[:n_interactions]

            base_time = datetime(2024, 7, 1)
            for iid, score in chosen:
                # 模拟更细粒度的行为
                dwell_time = np.random.exponential(30) + 5  # 停留时间（秒）
                interactions.append({
                    "user_id": uid,
                    "item_id": iid,
                    "score": score,              # 点击概率（内部标签，不用于训练）
                    "click": 1,                  # 隐式反馈：点击=1
                    "dwell_time": dwell_time,    # 停留时长
                    "timestamp": base_time + timedelta(
                        seconds=np.random.randint(0, 86400 * 90)
                    ),
                })

        return pd.DataFrame(interactions)

    # ==================== 主流程 ====================
    def generate(self) -> tuple:
        """生成完整数据集"""
        print("=" * 50)
        print("生成新闻推荐数据集...")
        print("=" * 50)

        print(f"[1/3] 生成 {DC.N_USERS} 个用户...")
        users = self._generate_users()
        print(f"    用户特征: {users.columns.tolist()}")

        print(f"[2/3] 生成 {DC.N_ITEMS} 篇新闻文章...")
        items = self._generate_items()
        print(f"    文章特征: {items.columns.tolist()}")

        print(f"[3/3] 生成用户-文章交互记录...")
        interactions = self._generate_interactions(users, items)
        print(f"    交互数: {len(interactions)}")
        print(f"    稀疏度: {len(interactions) / (DC.N_USERS * DC.N_ITEMS):.4%}")

        # 统计信息
        print(f"\n数据统计:")
        print(f"  人均交互: {len(interactions) / DC.N_USERS:.1f}")
        print(f"  篇均交互: {len(interactions) / DC.N_ITEMS:.1f}")
        print(f"  互动用户覆盖率: {interactions['user_id'].nunique() / DC.N_USERS:.1%}")
        print(f"  被互动文章覆盖率: {interactions['item_id'].nunique() / DC.N_ITEMS:.1%}")

        return users, items, interactions


if __name__ == "__main__":
    gen = NewsDataGenerator()
    users, items, interactions = gen.generate()

    print("\n用户样例:")
    print(users.head())
    print("\n文章样例:")
    print(items.head())
    print("\n交互样例:")
    print(interactions.head())
