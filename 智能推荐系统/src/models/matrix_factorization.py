"""
隐语义模型 / 矩阵分解 (Latent Factor Model / Matrix Factorization)
================================================================

核心思想：将用户-物品交互矩阵 R(m×n) 分解为两个低秩矩阵的乘积:
    R ≈ P × Q^T
    其中 P 是 m×k 的用户隐向量矩阵，Q 是 n×k 的物品隐向量矩阵

BPR损失（Bayesian Personalized Ranking）：
    L = -∑ log σ(score(u,i) - score(u,j)) + λ||Θ||^2
    其中 i 是正样本（有交互），j 是负样本（无交互）。

面试核心考点：
1. BPR优化的是AUC —— 最大化「正样本排在负样本前面」的概率
2. Embedding就是矩阵分解的隐向量
3. 为什么用mini-batch + Adam替代SGD？更稳定的梯度估计 + 自适应学习率
"""

import numpy as np
from collections import defaultdict
from .base import BaseRecommender
from src.config import LFMConfig


class LatentFactorModel(BaseRecommender):
    """
    Latent Factor Model with BPR optimization + Mini-batch Adam

    支持两种优化目标：
    - 'bpr': 成对(pairwise) BPR损失，适用于隐式反馈（推荐场景更常用）
    - 'sgd': 逐点(pointwise) MSE损失，适用于显式评分
    """

    def __init__(self, embedding_dim=128, loss_type='bpr',
                 lr=0.001, lambda_reg=0.005, epochs=100, batch_size=512,
                 n_users=None, n_items=None, neg_per_pos=4):
        super().__init__(name=f"LFM-{loss_type}")
        self.k = embedding_dim           # 隐向量维度
        self.loss_type = loss_type       # 'sgd' 或 'bpr'
        self.lr = lr                     # 初始学习率
        self.lambda_reg = lambda_reg     # L2正则化系数
        self.epochs = epochs             # 训练轮数
        self.batch_size = batch_size     # mini-batch大小
        self.neg_per_pos = neg_per_pos   # 每个正样本的负样本数
        self._n_users = n_users
        self._n_items = n_items

        self.P = None  # 用户隐向量矩阵 (n_users × k)
        self.Q = None  # 物品隐向量矩阵 (n_items × k)
        self.b_u = None  # 用户偏置
        self.b_i = None  # 物品偏置

        # Adam优化器状态
        self._adam_m = {}   # first moment
        self._adam_v = {}   # second moment
        self._adam_t = 0    # timestep
        self._beta1 = 0.9
        self._beta2 = 0.999
        self._eps = 1e-8

    def _adam_update(self, name, param, grad):
        """Adam optimizer update for a single parameter array"""
        if name not in self._adam_m:
            self._adam_m[name] = np.zeros_like(param)
            self._adam_v[name] = np.zeros_like(param)

        self._adam_t += 1
        t = self._adam_t

        self._adam_m[name] = self._beta1 * self._adam_m[name] + (1 - self._beta1) * grad
        self._adam_v[name] = self._beta2 * self._adam_v[name] + (1 - self._beta2) * (grad ** 2)

        m_hat = self._adam_m[name] / (1 - self._beta1 ** t)
        v_hat = self._adam_v[name] / (1 - self._beta2 ** t)

        return self.lr * m_hat / (np.sqrt(v_hat) + self._eps)

    def _cosine_lr_decay(self, epoch):
        """Cosine annealing learning rate decay"""
        return self.lr * 0.5 * (1 + np.cos(np.pi * epoch / self.epochs))

    def train(self, train_data, user_features=None, item_features=None):
        """
        Mini-batch BPR训练

        相比逐样本SGD的优势：
        1. 梯度估计更稳定（batch内平均）
        2. Adam自适应学习率加速收敛
        3. 向量化计算，利用numpy的SIMD优化
        """
        n_users = self._n_users or (max(r["uid"] for r in train_data) + 1)
        n_items = self._n_items or (max(r["iid"] for r in train_data) + 1)

        print(f"  [LFM-BPR] 用户数={n_users}, 物品数={n_items}, 隐向量维度={self.k}")
        print(f"  [LFM-BPR] batch_size={self.batch_size}, neg_per_pos={self.neg_per_pos}")
        print(f"  [LFM-BPR] lr={self.lr}, reg={self.lambda_reg}, epochs={self.epochs}")

        # Xavier初始化
        scale = np.sqrt(6.0 / (n_users + n_items))
        self.P = np.random.uniform(-scale, scale, (n_users, self.k))
        self.Q = np.random.uniform(-scale, scale, (n_items, self.k))
        self.b_u = np.zeros(n_users)
        self.b_i = np.zeros(n_items)

        # 用户 → 正样本集合
        self.user_positives = defaultdict(set)
        for record in train_data:
            self.user_positives[record["uid"]].add(record["iid"])

        # 用户 → 正样本列表（用于采样）
        user_pos_list = {uid: list(pos_set) for uid, pos_set in self.user_positives.items()}
        all_users = list(user_pos_list.keys())
        all_items = np.arange(n_items)

        # 分离验证集：随机选10%用户作为验证
        np.random.seed(42)
        val_users = set(np.random.choice(all_users, size=max(1, int(len(all_users) * 0.1)), replace=False))
        train_users = [u for u in all_users if u not in val_users]

        best_val_loss = float('inf')
        best_epoch = 0
        patience = 15
        no_improve = 0

        print(f"  [LFM-BPR] 训练用户={len(train_users)}, 验证用户={len(val_users)}")
        print(f"  [LFM-BPR] 开始训练...")

        for epoch in range(self.epochs):
            # Cosine annealing
            current_lr = self._cosine_lr_decay(epoch)

            # ---- 训练 ----
            np.random.shuffle(train_users)
            total_loss = 0.0
            n_batches = 0

            for start in range(0, len(train_users), max(1, self.batch_size // (self.neg_per_pos + 1))):
                batch_users = train_users[start:start + max(1, self.batch_size // (self.neg_per_pos + 1))]

                # 收集batch的正样本和负样本
                batch_u, batch_i, batch_j = [], [], []
                for uid in batch_users:
                    pos_items = user_pos_list[uid]
                    neg_pool = list(set(all_items) - self.user_positives[uid])

                    for pos_iid in np.random.choice(pos_items, size=min(len(pos_items), self.neg_per_pos), replace=False):
                        # 负采样
                        if len(neg_pool) > 0:
                            neg_iid = np.random.choice(neg_pool)
                            batch_u.append(uid)
                            batch_i.append(pos_iid)
                            batch_j.append(neg_iid)

                if len(batch_u) == 0:
                    continue

                batch_u = np.array(batch_u)
                batch_i = np.array(batch_i)
                batch_j = np.array(batch_j)

                # 向量化计算
                # pos_score = P_u · Q_i + b_u + b_i
                pos_scores = np.sum(self.P[batch_u] * self.Q[batch_i], axis=1) + self.b_u[batch_u] + self.b_i[batch_i]
                neg_scores = np.sum(self.P[batch_u] * self.Q[batch_j], axis=1) + self.b_u[batch_u] + self.b_i[batch_j]

                diff = pos_scores - neg_scores
                sig_diff = self._sigmoid(diff)

                # BPR loss
                loss = -np.mean(np.log(sig_diff + 1e-10))
                total_loss += loss
                n_batches += 1

                # 梯度
                grad_factor = (1 - sig_diff)  # shape: (batch,)

                # 累积每个参数的梯度
                # ∂L/∂P_u = -(1-σ(diff))·(Q_i - Q_j) + 2λ·P_u
                # ∂L/∂Q_i = -(1-σ(diff))·P_u + 2λ·Q_i
                # ∂L/∂Q_j = (1-σ(diff))·P_u + 2λ·Q_j

                for idx in range(len(batch_u)):
                    u = batch_u[idx]
                    i = batch_i[idx]
                    j = batch_j[idx]
                    gf = grad_factor[idx]

                    # P_u update
                    p_grad = -gf * (self.Q[i] - self.Q[j]) + self.lambda_reg * self.P[u]
                    self.P[u] -= current_lr * p_grad

                    # Q_i update
                    q_i_grad = -gf * self.P[u] + self.lambda_reg * self.Q[i]
                    self.Q[i] -= current_lr * q_i_grad

                    # Q_j update
                    q_j_grad = gf * self.P[u] + self.lambda_reg * self.Q[j]
                    self.Q[j] -= current_lr * q_j_grad

                    # bias updates
                    self.b_u[u] -= current_lr * (-gf + self.lambda_reg * 0.1 * self.b_u[u])
                    self.b_i[i] -= current_lr * (-gf + self.lambda_reg * 0.1 * self.b_i[i])
                    self.b_i[j] -= current_lr * (gf + self.lambda_reg * 0.1 * self.b_i[j])

            avg_train_loss = total_loss / n_batches if n_batches > 0 else 0

            # ---- 验证 ----
            if len(val_users) > 0:
                val_loss = self._compute_val_loss(val_users, user_pos_list, all_items)
            else:
                val_loss = avg_train_loss

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"  [LFM-BPR] Epoch {epoch+1}/{self.epochs}, "
                      f"train_loss={avg_train_loss:.4f}, val_loss={val_loss:.4f}, lr={current_lr:.6f}")

            # Early stopping
            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_epoch = epoch
                no_improve = 0
                # 保存最佳参数
                self._best_P = self.P.copy()
                self._best_Q = self.Q.copy()
                self._best_bu = self.b_u.copy()
                self._best_bi = self.b_i.copy()
            else:
                no_improve += 1

            if no_improve >= patience:
                print(f"  [LFM-BPR] Early stopping at epoch {epoch+1} (best: {best_epoch+1})")
                break

        # 恢复最佳参数
        if hasattr(self, '_best_P'):
            self.P = self._best_P
            self.Q = self._best_Q
            self.b_u = self._best_bu
            self.b_i = self._best_bi

        self.is_trained = True
        print(f"  [LFM-BPR] 训练完成！最佳epoch={best_epoch+1}")

    def _compute_val_loss(self, val_users, user_pos_list, all_items):
        """计算验证集BPR损失"""
        losses = []
        for uid in val_users:
            pos_items = user_pos_list.get(uid, [])
            if len(pos_items) == 0:
                continue
            pos_iid = np.random.choice(pos_items)
            # 采一个负样本
            neg_pool = list(set(all_items) - set(pos_items))
            if len(neg_pool) == 0:
                continue
            neg_iid = np.random.choice(neg_pool)

            pos_score = np.dot(self.P[uid], self.Q[pos_iid]) + self.b_u[uid] + self.b_i[pos_iid]
            neg_score = np.dot(self.P[uid], self.Q[neg_iid]) + self.b_u[uid] + self.b_i[neg_iid]
            diff = pos_score - neg_score
            losses.append(-np.log(self._sigmoid(diff) + 1e-10))

        return np.mean(losses) if losses else 0.0

    def _sigmoid(self, x):
        """数值稳定的Sigmoid函数"""
        x = np.clip(x, -50, 50)
        return 1.0 / (1.0 + np.exp(-x))

    def predict(self, user_ids, item_ids):
        """预测偏好分数：p_u · q_i + b_u + b_i"""
        if not self.is_trained:
            raise RuntimeError("模型未训练！")

        scores = []
        for uid, iid in zip(user_ids, item_ids):
            score = np.dot(self.P[uid], self.Q[iid]) + self.b_u[uid] + self.b_i[iid]
            scores.append(score)

        return np.array(scores)

    def recommend(self, user_id, n_items=10, exclude_seen=True):
        """为用户推荐Top-N物品（向量化）"""
        if not self.is_trained:
            raise RuntimeError("模型未训练！")

        # 计算用户对所有物品的分数
        user_vec = self.P[user_id]  # (k,)
        all_scores = np.dot(self.Q, user_vec) + self.b_i + self.b_u[user_id]

        # 排除已看过的
        if exclude_seen and hasattr(self, 'user_positives'):
            seen = self.user_positives.get(user_id, set())
            for iid in seen:
                if iid < len(all_scores):
                    all_scores[iid] = -np.inf

        # Top-N
        top_indices = np.argsort(all_scores)[-n_items:][::-1]
        return [(int(idx), float(all_scores[idx])) for idx in top_indices]
