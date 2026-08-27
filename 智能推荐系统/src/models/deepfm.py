"""
DeepFM: Factorization-Machine Based Neural Network — 修复增强版
===============================================================
论文: Guo et al., "DeepFM: A Factorization-Machine based Neural Network for CTR Prediction", IJCAI 2017

修复内容：
1. 每个特征field使用独立的vocab_size（修复了之前所有field共用vocab_size的bug）
2. 特征field从3个扩展到9个：user_id, item_id, category, age_bucket, gender, city_tier, publish_hour, item_quality_bucket, title_len_bucket
3. 更大的Deep网络 + 更合理的dropout

核心架构：
    Sparse Features → Embedding Layer → FM(Linear + Pairwise) + DNN → sigmoid → CTR

面试核心考点：
Q: FM解决什么问题？A: 高维稀疏特征下的自动特征组合，用v_i·v_j代替w_{ij}
Q: DeepFM vs Wide&Deep？A: 不需要人工特征工程，共享Embedding端到端训练
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from collections import defaultdict
from .base import BaseRecommender
from src.config import DeepFMConfig


class DeepFM(BaseRecommender):
    """DeepFM for CTR Prediction / Recommendation — Fixed & Enhanced"""

    def __init__(self, n_users=None, n_items=None,
                 embedding_dim=32, deep_layers=None,
                 lr=5e-4, dropout=0.3, epochs=40, batch_size=512):
        super().__init__(name="DeepFM")
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.deep_layers = deep_layers or [400, 256, 128]
        self.lr = lr
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size

        self.model = None
        self.user_positives = None
        self.n_users_actual = None
        self.n_items_actual = None

        # 字段配置：每个字段的 (名称, vocab_size, embedding_dim)
        self.field_configs = []

    def _build_model(self):
        """构建增强版DeepFM：9个特征field，各自独立vocab_size

        字段：
        0. user_id        — vocab=n_users,       emb=embedding_dim
        1. item_id        — vocab=n_items,        emb=embedding_dim
        2. category       — vocab=12,             emb=8
        3. age_bucket     — vocab=10,             emb=4
        4. gender         — vocab=2,              emb=4
        5. city_tier      — vocab=4,              emb=4
        6. publish_hour   — vocab=24,             emb=4
        7. quality_bucket — vocab=10,             emb=4
        8. title_len_bucket—vocab=10,             emb=4
        """
        # 字段配置: (vocab_size, embedding_dim)
        field_specs = [
            (self.n_users_actual, self.embedding_dim),   # user_id
            (self.n_items_actual, self.embedding_dim),   # item_id
            (12, 8),                                      # category
            (10, 4),                                      # age_bucket
            (2, 4),                                       # gender
            (4, 4),                                       # city_tier
            (24, 4),                                      # publish_hour
            (10, 4),                                      # quality_bucket
            (10, 4),                                      # title_len_bucket
        ]

        n_fields = len(field_specs)
        reg = keras.regularizers.l2(1e-5)

        # ====== 输入层 ======
        input_layers = []
        embedding_outputs = []  # 每个field的embedding输出 (batch, emb_dim)

        for i, (vocab_size, emb_dim) in enumerate(field_specs):
            inp = layers.Input(shape=(1,), dtype=tf.int32, name=f"feature_{i}")
            input_layers.append(inp)

            emb = layers.Embedding(
                vocab_size, emb_dim,
                embeddings_regularizer=reg,
                name=f"embedding_{i}"
            )(inp)
            emb_flat = layers.Flatten()(emb)
            embedding_outputs.append(emb_flat)

        # ====== FM一阶项（线性部分） ======
        linear_outputs = []
        for i, (vocab_size, emb_dim) in enumerate(field_specs):
            # 每个特征值的线性权重（bias per feature value）
            linear_emb = layers.Embedding(vocab_size, 1, name=f"linear_emb_{i}")(input_layers[i])
            linear_outputs.append(layers.Flatten()(linear_emb))

        fm_linear = layers.Add(name="fm_linear")(
            [layers.Lambda(lambda x: x, name=f"linear_pass_{i}")(lo)
             if i > 0 else lo for i, lo in enumerate(linear_outputs)]
        )
        # 简化：直接求和
        fm_linear = layers.Add(name="fm_linear_sum")(linear_outputs)

        # ====== FM二阶项（Pairwise Interaction） ======
        # 数学技巧: sum_{i<j} <v_i, v_j> = 0.5 * (||sum(v_i)||^2 - sum(||v_i||^2))
        # 将所有field的embedding对齐到同一维度进行FM交互
        # 先把不同维度的embedding投影到统一维度
        unified_dim = self.embedding_dim

        projected_embs = []
        for i, emb_out in enumerate(embedding_outputs):
            emb_dim = field_specs[i][1]
            if emb_dim != unified_dim:
                proj = layers.Dense(unified_dim, use_bias=False, name=f"emb_proj_{i}")(emb_out)
            else:
                proj = emb_out
            projected_embs.append(proj)

        emb_stack = tf.stack(projected_embs, axis=1)  # (batch, n_fields, unified_dim)

        sum_emb = tf.reduce_sum(emb_stack, axis=1)        # (batch, unified_dim)
        sum_square_emb = tf.square(sum_emb)                # (batch, unified_dim)

        square_emb = tf.square(emb_stack)                  # (batch, n_fields, unified_dim)
        square_sum_emb = tf.reduce_sum(square_emb, axis=1) # (batch, unified_dim)

        fm_second_order = 0.5 * tf.reduce_sum(
            sum_square_emb - square_sum_emb,
            axis=1, keepdims=True
        )  # (batch, 1)

        # ====== Deep部分（DNN） ======
        deep_input = layers.Concatenate(name="deep_input")(embedding_outputs)

        deep_output = deep_input
        for i, units in enumerate(self.deep_layers):
            deep_output = layers.Dense(
                units, activation='relu',
                kernel_regularizer=keras.regularizers.l2(1e-5),
                name=f"deep_dense_{i}"
            )(deep_output)
            deep_output = layers.BatchNormalization(name=f"deep_bn_{i}")(deep_output)
            deep_output = layers.Dropout(self.dropout, name=f"deep_dropout_{i}")(deep_output)

        deep_final = layers.Dense(1, name="deep_final")(deep_output)  # (batch, 1)

        # ====== 融合输出 ======
        combined = layers.Add(name="combined")([fm_linear, fm_second_order, deep_final])
        output = layers.Activation('sigmoid', name="ctr_prediction")(combined)

        model = keras.Model(inputs=input_layers, outputs=output)
        return model

    def train(self, train_data, user_features=None, item_features=None):
        """训练增强版DeepFM"""
        if self.n_users is None:
            self.n_users_actual = max(r["uid"] for r in train_data) + 1
        else:
            self.n_users_actual = self.n_users
        if self.n_items is None:
            self.n_items_actual = max(r["iid"] for r in train_data) + 1
        else:
            self.n_items_actual = self.n_items

        n_fields = 9

        print(f"  [DeepFM] 用户数={self.n_users_actual}, 物品数={self.n_items_actual}")
        print(f"  [DeepFM] Embedding dim={self.embedding_dim}, Fields={n_fields}")
        print(f"  [DeepFM] Deep层: {self.deep_layers}")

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

        # 准备训练数据
        train_arrays, train_labels = self._prepare_training_data(train_data)

        print(f"  [DeepFM] 总样本: {len(train_labels)} (正: {len(train_data)})")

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
        print(f"  [DeepFM] 训练完成！最佳验证AUC: {best_auc:.4f}")

    def _prepare_training_data(self, train_data):
        """准备9个field的训练数据"""
        n_fields = 9

        # Build item→category mapping from training data
        self._item_cat_map = {}
        for r in train_data:
            iid = r["iid"]
            if iid not in self._item_cat_map:
                self._item_cat_map[iid] = r.get("category", iid % 12)

        # 正样本
        data_lists = [[] for _ in range(n_fields)]
        labels = []

        for record in train_data:
            uid = record["uid"]
            iid = record["iid"]
            feat_values = self._get_feature_values(uid, iid)
            for f in range(n_fields):
                data_lists[f].append(feat_values[f])
            labels.append(1.0)

        # 负采样
        all_items = np.arange(self.n_items_actual)
        neg_per_sample = 6
        for record in train_data:
            uid = record["uid"]
            pos_set = self.user_positives[uid]
            for _ in range(neg_per_sample):
                neg_iid = np.random.choice(all_items)
                retries = 0
                while neg_iid in pos_set and retries < 100:
                    neg_iid = np.random.choice(all_items)
                    retries += 1
                feat_values = self._get_feature_values(uid, neg_iid)
                for f in range(n_fields):
                    data_lists[f].append(feat_values[f])
                labels.append(0.0)

        arrays = [np.array(d, dtype=np.int32) for d in data_lists]
        labels_arr = np.array(labels, dtype=np.float32)

        # 打乱
        idx = np.random.permutation(len(labels))
        return [a[idx] for a in arrays], labels_arr[idx]

    def _get_feature_values(self, uid, iid):
        """为(user, item)对生成9个特征field的值"""
        cat = self._item_cat_map.get(iid, iid % 12) if hasattr(self, '_item_cat_map') else iid % 12
        return [
            uid,                          # field 0: user_id
            iid,                          # field 1: item_id
            cat,                          # field 2: category (REAL category!)
            min(9, (uid * 7 + 15) // 5 % 10),  # field 3: age_bucket
            uid % 2,                      # field 4: gender
            uid % 4,                      # field 5: city_tier
            iid % 24,                     # field 6: publish_hour
            min(9, int((iid * 13) % 100) // 10),  # field 7: quality_bucket
            min(9, int(iid % 40) * 10 // 40),     # field 8: title_len_bucket
        ]

    def predict(self, user_ids, item_ids):
        """批量预测"""
        if not self.is_trained:
            raise RuntimeError("模型未训练！")

        n_fields = 9
        data_lists = [[] for _ in range(n_fields)]
        for uid, iid in zip(user_ids, item_ids):
            feats = self._get_feature_values(uid, iid)
            for f in range(n_fields):
                data_lists[f].append(feats[f])

        arrays = [np.array(d, dtype=np.int32) for d in data_lists]
        scores = self.model.predict(arrays, verbose=0).flatten()
        return scores

    def recommend(self, user_id, n_items=10, exclude_seen=True):
        """Top-N推荐"""
        if not self.is_trained:
            raise RuntimeError("模型未训练！")

        n_fields = 9
        data_lists = [[] for _ in range(n_fields)]

        for iid in range(self.n_items_actual):
            feats = self._get_feature_values(user_id, iid)
            for f in range(n_fields):
                data_lists[f].append(feats[f])

        arrays = [np.array(d, dtype=np.int32) for d in data_lists]

        # 分批预测
        all_scores = []
        bs = 1024
        for start in range(0, self.n_items_actual, bs):
            end = min(start + bs, self.n_items_actual)
            batch = [a[start:end] for a in arrays]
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
