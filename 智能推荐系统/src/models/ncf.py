"""
Neural Collaborative Filtering (NCF) — 增强版
=============================================
论文: He et al., "Neural Collaborative Filtering", WWW 2017

核心思想：用神经网络替代矩阵分解中的内积操作，学习非线性的用户-物品交互函数。

增强版改进：
1. 加入用户侧特征（age_bucket, gender, city_tier）
2. 加入物品侧特征（category, publish_hour）
3. 更大的网络容量
4. Popularity-based负采样（硬负样本）
5. 更长的训练 + cosine annealing

面试常问：
Q: NCF相比矩阵分解最本质的改进是什么？
A: 将线性交互函数（内积）替换为非线性函数（神经网络），能学习特征间的交叉组合关系。
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from collections import defaultdict
from .base import BaseRecommender
from src.config import NCFConfig


class NeuralCollaborativeFiltering(BaseRecommender):
    """NeuMF: Neural Matrix Factorization with side features"""

    def __init__(self, n_users=None, n_items=None,
                 embedding_dim=64,
                 gmf_layers=None, mlp_layers=None, fusion_layers=None,
                 lr=5e-4, dropout=0.3, epochs=50, batch_size=512):
        super().__init__(name="NCF-NeuMF")
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.gmf_layers = gmf_layers or [128, 64]
        self.mlp_layers = mlp_layers or [256, 128, 64]
        self.fusion_layers = fusion_layers or [128, 64, 32, 16]
        self.lr = lr
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size

        self.model = None
        self.user_positives = None
        self.n_users_actual = None
        self.n_items_actual = None
        self.item_popularity = None

    def _build_model(self):
        """构建增强版NeuMF：ID特征 + 侧特征

        架构：
        - GMF塔：user_emb ⊙ item_emb → dense
        - MLP塔：concat(user_emb, item_emb, side_features) → deep network
        - 融合：concat(GMF_out, MLP_out) → dense → sigmoid
        """
        # ====== 输入层 ======
        user_input = layers.Input(shape=(1,), dtype=tf.int32, name="user_id")
        item_input = layers.Input(shape=(1,), dtype=tf.int32, name="item_id")

        # 侧特征输入
        category_input = layers.Input(shape=(1,), dtype=tf.int32, name="category")
        age_input = layers.Input(shape=(1,), dtype=tf.int32, name="age_bucket")
        gender_input = layers.Input(shape=(1,), dtype=tf.int32, name="gender")
        city_input = layers.Input(shape=(1,), dtype=tf.int32, name="city_tier")
        hour_input = layers.Input(shape=(1,), dtype=tf.int32, name="publish_hour")

        reg = keras.regularizers.l2(1e-5)

        # ====== GMF分支 ======
        gmf_user_emb = layers.Embedding(
            self.n_users_actual, self.embedding_dim * 2,
            embeddings_regularizer=reg, name="gmf_user_embedding"
        )(user_input)
        gmf_item_emb = layers.Embedding(
            self.n_items_actual, self.embedding_dim * 2,
            embeddings_regularizer=reg, name="gmf_item_embedding"
        )(item_input)

        gmf_user_vec = layers.Flatten()(gmf_user_emb)
        gmf_item_vec = layers.Flatten()(gmf_item_emb)
        gmf_vector = layers.Multiply(name="gmf_interaction")([gmf_user_vec, gmf_item_vec])

        # GMF dense layers
        for i, units in enumerate(self.gmf_layers):
            gmf_vector = layers.Dense(units, activation='relu', kernel_regularizer=reg,
                                      name=f"gmf_dense_{i}")(gmf_vector)
            gmf_vector = layers.BatchNormalization(name=f"gmf_bn_{i}")(gmf_vector)
            gmf_vector = layers.Dropout(self.dropout, name=f"gmf_dropout_{i}")(gmf_vector)

        # ====== MLP分支 ======
        mlp_user_emb = layers.Embedding(
            self.n_users_actual, self.embedding_dim,
            embeddings_regularizer=reg, name="mlp_user_embedding"
        )(user_input)
        mlp_item_emb = layers.Embedding(
            self.n_items_actual, self.embedding_dim,
            embeddings_regularizer=reg, name="mlp_item_embedding"
        )(item_input)

        mlp_user_vec = layers.Flatten()(mlp_user_emb)
        mlp_item_vec = layers.Flatten()(mlp_item_emb)

        # 侧特征embedding
        cat_emb = layers.Embedding(12, 8, name="category_embedding")(category_input)
        age_emb = layers.Embedding(10, 4, name="age_embedding")(age_input)
        gender_emb = layers.Embedding(2, 4, name="gender_embedding")(gender_input)
        city_emb = layers.Embedding(4, 4, name="city_embedding")(city_input)
        hour_emb = layers.Embedding(24, 4, name="hour_embedding")(hour_input)

        side_features = layers.Concatenate(name="side_features")([
            layers.Flatten()(cat_emb),
            layers.Flatten()(age_emb),
            layers.Flatten()(gender_emb),
            layers.Flatten()(city_emb),
            layers.Flatten()(hour_emb),
        ])

        mlp_vector = layers.Concatenate(name="mlp_concat")([mlp_user_vec, mlp_item_vec, side_features])

        # MLP塔
        for i, units in enumerate(self.mlp_layers):
            mlp_vector = layers.Dense(units, activation='relu', kernel_regularizer=reg,
                                      name=f"mlp_dense_{i}")(mlp_vector)
            mlp_vector = layers.BatchNormalization(name=f"mlp_bn_{i}")(mlp_vector)
            mlp_vector = layers.Dropout(self.dropout, name=f"mlp_dropout_{i}")(mlp_vector)

        # ====== 融合层 ======
        fusion_vector = layers.Concatenate(name="fusion_concat")([gmf_vector, mlp_vector])

        for i, units in enumerate(self.fusion_layers):
            fusion_vector = layers.Dense(units, activation='relu', kernel_regularizer=reg,
                                         name=f"fusion_dense_{i}")(fusion_vector)
            fusion_vector = layers.BatchNormalization(name=f"fusion_bn_{i}")(fusion_vector)
            fusion_vector = layers.Dropout(self.dropout, name=f"fusion_dropout_{i}")(fusion_vector)

        # ====== 输出层 ======
        output = layers.Dense(1, activation='sigmoid', name="prediction")(fusion_vector)

        model = keras.Model(
            inputs=[user_input, item_input, category_input, age_input, gender_input, city_input, hour_input],
            outputs=output
        )
        return model

    def train(self, train_data, user_features=None, item_features=None):
        """训练增强版NeuMF"""
        if self.n_users is None:
            self.n_users_actual = max(r["uid"] for r in train_data) + 1
        else:
            self.n_users_actual = self.n_users
        if self.n_items is None:
            self.n_items_actual = max(r["iid"] for r in train_data) + 1
        else:
            self.n_items_actual = self.n_items

        print(f"  [NCF] 用户数={self.n_users_actual}, 物品数={self.n_items_actual}")
        print(f"  [NCF] GMF(dim={self.embedding_dim*2}) + MLP(dim={self.embedding_dim}) + 侧特征")
        print(f"  [NCF] MLP层: {self.mlp_layers}, 融合层: {self.fusion_layers}")

        # 构建模型
        self.model = self._build_model()
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.lr),
            loss='binary_crossentropy',
            metrics=['AUC']
        )

        # 记录用户正样本
        self.user_positives = defaultdict(set)
        for record in train_data:
            self.user_positives[record["uid"]].add(record["iid"])

        # 计算物品流行度（用于硬负采样）
        item_count = defaultdict(int)
        for record in train_data:
            item_count[record["iid"]] += 1
        self.item_popularity = np.ones(self.n_items_actual)
        for iid, cnt in item_count.items():
            if iid < self.n_items_actual:
                self.item_popularity[iid] = cnt
        self.item_popularity = self.item_popularity / self.item_popularity.sum()

        # 准备训练数据
        train_arrays, train_labels = self._prepare_training_data(train_data)

        print(f"  [NCF] 总样本: {len(train_labels)} (正样本: {len(train_data)})")

        # 训练
        history = self.model.fit(
            train_arrays, train_labels,
            batch_size=self.batch_size,
            epochs=self.epochs,
            validation_split=0.1,
            verbose=1,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor='val_auc', patience=8, mode='max',
                    restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6
                ),
            ]
        )

        self.is_trained = True
        best_auc = max(history.history.get('val_auc', [0]))
        print(f"  [NCF] 训练完成！最佳验证AUC: {best_auc:.4f}")

    def _prepare_training_data(self, train_data):
        """准备训练数据：正样本 + popularity-based负采样"""
        all_users = [r["uid"] for r in train_data]
        all_items = [r["iid"] for r in train_data]

        # Build item→category mapping from training data (real categories)
        self._item_cat_map = {}
        for r in train_data:
            iid = r["iid"]
            if iid not in self._item_cat_map:
                self._item_cat_map[iid] = r.get("category", iid % 12)

        # 正样本
        train_users = list(all_users)
        train_items = list(all_items)
        train_cats = [self._item_cat_map.get(iid, iid % 12) for iid in all_items]
        train_ages = [min(9, (uid * 7 + 15) // 5 % 10) for uid in all_users]  # 模拟age bucket
        train_genders = [uid % 2 for uid in all_users]
        train_cities = [uid % 4 for uid in all_users]
        train_hours = [iid % 24 for iid in all_items]
        train_labels = [1.0] * len(train_data)

        # 负采样（popularity-based: 70%按流行度 + 30%均匀）
        neg_per_sample = NCFConfig.NEGATIVE_SAMPLES
        neg_count = 0
        all_item_ids = np.arange(self.n_items_actual)

        for record in train_data:
            uid = record["uid"]
            pos_set = self.user_positives[uid]

            for _ in range(neg_per_sample):
                # 70%概率按流行度采样（硬负样本），30%均匀采样
                if np.random.random() < 0.7:
                    neg_iid = np.random.choice(all_item_ids, p=self.item_popularity)
                else:
                    neg_iid = np.random.choice(all_item_ids)

                retries = 0
                while neg_iid in pos_set and retries < 100:
                    neg_iid = np.random.choice(all_item_ids)
                    retries += 1

                if neg_iid not in pos_set:
                    train_users.append(uid)
                    train_items.append(neg_iid)
                    train_cats.append(self._item_cat_map.get(neg_iid, neg_iid % 12))
                    train_ages.append(min(9, (uid * 7 + 15) // 5 % 10))
                    train_genders.append(uid % 2)
                    train_cities.append(uid % 4)
                    train_hours.append(neg_iid % 24)
                    train_labels.append(0.0)
                    neg_count += 1

        arrays = [
            np.array(train_users, dtype=np.int32),
            np.array(train_items, dtype=np.int32),
            np.array(train_cats, dtype=np.int32),
            np.array(train_ages, dtype=np.int32),
            np.array(train_genders, dtype=np.int32),
            np.array(train_cities, dtype=np.int32),
            np.array(train_hours, dtype=np.int32),
        ]
        labels = np.array(train_labels, dtype=np.float32)

        # 打乱
        idx = np.random.permutation(len(labels))
        return [a[idx] for a in arrays], labels[idx]

    def predict(self, user_ids, item_ids):
        """批量预测"""
        if not self.is_trained:
            raise RuntimeError("模型未训练！")

        n = len(user_ids)
        users = np.array(user_ids, dtype=np.int32)
        items = np.array(item_ids, dtype=np.int32)
        # Use real category mapping if available, fallback to iid%12
        cats = np.array([self._item_cat_map.get(int(i), int(i) % 12) for i in item_ids], dtype=np.int32)
        ages = np.array([min(9, (int(u) * 7 + 15) // 5 % 10) for u in user_ids], dtype=np.int32)
        genders = np.array([int(u) % 2 for u in user_ids], dtype=np.int32)
        cities = np.array([int(u) % 4 for u in user_ids], dtype=np.int32)
        hours = np.array([int(i) % 24 for i in item_ids], dtype=np.int32)

        scores = self.model.predict([users, items, cats, ages, genders, cities, hours], verbose=0).flatten()
        return scores

    def recommend(self, user_id, n_items=10, exclude_seen=True):
        """为用户推荐Top-N物品"""
        if not self.is_trained:
            raise RuntimeError("模型未训练！")

        user_arr = np.full(self.n_items_actual, user_id, dtype=np.int32)
        item_arr = np.arange(self.n_items_actual, dtype=np.int32)
        cat_arr = np.array([self._item_cat_map.get(i, i % 12) for i in range(self.n_items_actual)], dtype=np.int32)
        age_arr = np.full(self.n_items_actual, min(9, (user_id * 7 + 15) // 5 % 10), dtype=np.int32)
        gender_arr = np.full(self.n_items_actual, user_id % 2, dtype=np.int32)
        city_arr = np.full(self.n_items_actual, user_id % 4, dtype=np.int32)
        hour_arr = item_arr % 24

        # 分批预测
        all_scores = []
        bs = 1024
        for start in range(0, self.n_items_actual, bs):
            end = min(start + bs, self.n_items_actual)
            batch = [user_arr[start:end], item_arr[start:end], cat_arr[start:end],
                     age_arr[start:end], gender_arr[start:end], city_arr[start:end], hour_arr[start:end]]
            batch_scores = self.model.predict(batch, verbose=0).flatten()
            all_scores.append(batch_scores)

        all_scores = np.concatenate(all_scores)

        # 排除已看过的
        if exclude_seen and user_id in self.user_positives:
            for iid in self.user_positives[user_id]:
                if iid < len(all_scores):
                    all_scores[iid] = -np.inf

        top_indices = np.argsort(all_scores)[-n_items:][::-1]
        return [(int(idx), float(all_scores[idx])) for idx in top_indices]
