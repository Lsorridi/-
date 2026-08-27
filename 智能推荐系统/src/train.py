"""
训练流程编排器
==============
统一训练接口 + 模型集成（Ensemble）

面试加分项：
- 统一的实验管理：方便做消融实验（ablation study）
- 模型集成：通过加权融合多个模型的预测，提升整体效果
- 实验记录：便于在面试中展示实验结果
"""

import time
import json
import os
import numpy as np
from collections import defaultdict
from src.config import LFMConfig, NCFConfig, DeepFMConfig, MODEL_DIR
from src.models import (UserCF, ItemCF, LatentFactorModel,
                         ContentBasedRecommender, LightGBMRanker)

# 深度学习模型可选（需要TensorFlow）
try:
    from src.models import NeuralCollaborativeFiltering, DeepFM
    _HAS_TF = True
except ImportError:
    NeuralCollaborativeFiltering = None
    DeepFM = None
    _HAS_TF = False


class EnsembleRecommender:
    """
    加权集成推荐器

    工作原理：
    1. 对每个模型生成的推荐分数做min-max归一化
    2. 加权平均各模型的归一化分数
    3. 按集成分数排序生成最终推荐

    面试考点：
    Q: 为什么ensemble能提升效果？
    A: 不同模型学到的模式互补。CF捕获协同信号，内容模型捕获特征匹配，
       DL模型捕获非线性关系。组合起来能减少单一模型的偏差和方差。
    """

    def __init__(self, models, weights=None):
        """
        Args:
            models: list of (model, name) tuples
            weights: list of float weights (will be normalized)
        """
        self.models = models
        if weights is None:
            weights = [1.0] * len(models)
        total = sum(weights)
        self.weights = [w / total for w in weights]
        self.name = "Ensemble"
        self.is_trained = True

    def recommend(self, user_id, n_items=10, exclude_seen=True):
        """加权融合多模型推荐"""
        all_item_scores = defaultdict(float)

        for (model, model_name), weight in zip(self.models, self.weights):
            try:
                recs = model.recommend(user_id, n_items=100, exclude_seen=exclude_seen)
                if not recs:
                    continue

                # Min-max归一化该模型的分数
                scores = np.array([s for _, s in recs])
                s_min, s_max = scores.min(), scores.max()
                if s_max > s_min:
                    scores_norm = (scores - s_min) / (s_max - s_min)
                else:
                    scores_norm = np.ones_like(scores)

                for (iid, _), score_norm in zip(recs, scores_norm):
                    all_item_scores[iid] += weight * score_norm

            except Exception as e:
                print(f"  [Ensemble] 模型 {model_name} 推荐失败: {e}")

        # 排序
        sorted_items = sorted(all_item_scores.items(), key=lambda x: x[1], reverse=True)
        return [(iid, score) for iid, score in sorted_items[:n_items]]

    def predict(self, user_ids, item_ids):
        """批量预测（简单加权平均）"""
        all_scores = np.zeros(len(user_ids))
        valid_weights = 0.0

        for (model, _), weight in zip(self.models, self.weights):
            try:
                scores = model.predict(user_ids, item_ids)
                # Min-max归一化
                s_min, s_max = scores.min(), scores.max()
                if s_max > s_min:
                    scores = (scores - s_min) / (s_max - s_min)
                all_scores += weight * scores
                valid_weights += weight
            except Exception:
                continue

        if valid_weights > 0:
            all_scores /= valid_weights

        return all_scores

    def evaluate_hit_rate(self, test_data, k=10):
        """Ensemble HR@K"""
        hits = 0
        total = 0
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
        """Ensemble NDCG@K"""
        dcg_sum, idcg_sum, total = 0.0, 0.0, 0
        user_test_items = {}
        for record in test_data:
            uid = record["uid"]
            if uid not in user_test_items:
                user_test_items[uid] = defaultdict(int)
            user_test_items[uid][record["iid"]] = 1

        for uid, test_relevance in user_test_items.items():
            recs = self.recommend(uid, n_items=k)
            rec_items = [r[0] for r in recs]
            dcg = sum((1) / np.log2(rank + 2)
                      for rank, iid in enumerate(rec_items)
                      if test_relevance.get(iid, 0) > 0)
            ideal_rels = sorted(test_relevance.values(), reverse=True)[:k]
            idcg = sum((1) / np.log2(rank + 2) for rank in range(len(ideal_rels)))
            dcg_sum += dcg
            idcg_sum += idcg
            total += 1
        return dcg_sum / idcg_sum if idcg_sum > 0 else 0.0

    def evaluate_mrr(self, test_data, k=10):
        """Ensemble MRR@K"""
        rr_sum, total = 0.0, 0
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


class ExperimentRunner:
    """实验管理与模型训练"""

    def __init__(self, preprocessed_data):
        self.data = preprocessed_data
        # 将item_categories注入item_features，供模型使用
        if "item_categories" in self.data:
            self.data["item_features"]["item_categories"] = self.data["item_categories"]
        self.results = {}
        self.trained_models = []

    def run_all(self):
        """运行所有模型的训练和评估"""
        print("\n" + "=" * 60)
        print("开始模型对比实验")
        print("=" * 60)

        models = []

        # ---- 传统方法 ----
        models.append(UserCF(k_neighbors=50))
        models.append(ItemCF(k_neighbors=50))

        # ---- 矩阵分解 ----
        models.append(LatentFactorModel(
            embedding_dim=LFMConfig.EMBEDDING_DIM,
            loss_type='bpr',
            lr=LFMConfig.LEARNING_RATE,
            lambda_reg=LFMConfig.LAMBDA_REG,
            epochs=LFMConfig.EPOCHS,
            batch_size=LFMConfig.BATCH_SIZE,
            n_users=self.data["n_users"],
            n_items=self.data["n_items"],
            neg_per_pos=LFMConfig.NEG_SAMPLES_PER_POS,
        ))

        # ---- 内容推荐 ----
        models.append(ContentBasedRecommender(
            weight_category=0.55,
            weight_tags=0.25,
            weight_quality=0.10,
            weight_time=0.10,
        ))

        # ---- LightGBM ----
        if LightGBMRanker is not None:
            models.append(LightGBMRanker(
                num_leaves=255, max_depth=10, lr=0.05,
                n_iterations=500, early_stopping=50,
            ))

        # ---- 深度学习方法 (需要TensorFlow) ----
        if _HAS_TF:
            models.append(NeuralCollaborativeFiltering(
                n_users=self.data["n_users"],
                n_items=self.data["n_items"],
                embedding_dim=NCFConfig.EMBEDDING_DIM,
                gmf_layers=NCFConfig.GMF_LAYERS,
                mlp_layers=NCFConfig.MLP_LAYERS,
                fusion_layers=NCFConfig.FUSION_LAYERS,
                lr=NCFConfig.LEARNING_RATE,
                dropout=NCFConfig.DROPOUT_RATE,
                epochs=NCFConfig.EPOCHS,
                batch_size=NCFConfig.BATCH_SIZE,
            ))

            models.append(DeepFM(
                n_users=self.data["n_users"],
                n_items=self.data["n_items"],
                embedding_dim=DeepFMConfig.EMBEDDING_DIM,
                deep_layers=DeepFMConfig.DEEP_LAYERS,
                lr=DeepFMConfig.LEARNING_RATE,
                dropout=DeepFMConfig.DROPOUT_RATE,
                epochs=DeepFMConfig.EPOCHS,
                batch_size=DeepFMConfig.BATCH_SIZE,
            ))
        else:
            print("  ⚠️ TensorFlow 未安装，跳过深度学习模型")

        # 训练和评估每个模型
        for model in models:
            print(f"\n{'='*50}")
            print(f"训练模型: {model.name}")
            print(f"{'='*50}")

            start_time = time.time()

            try:
                model.train(
                    train_data=self.data["train"],
                    user_features=self.data["user_features"],
                    item_features=self.data["item_features"],
                )

                train_time = time.time() - start_time
                print(f"  训练耗时: {train_time:.1f}s")

                # 评估
                print(f"\n  评估 {model.name}...")
                hr10 = model.evaluate_hit_rate(self.data["test"], k=10)
                ndcg10 = model.evaluate_ndcg(self.data["test"], k=10)
                mrr10 = model.evaluate_mrr(self.data["test"], k=10)
                hr20 = model.evaluate_hit_rate(self.data["test"], k=20)
                ndcg20 = model.evaluate_ndcg(self.data["test"], k=20)

                self.results[model.name] = {
                    "HR@10": round(hr10, 4),
                    "NDCG@10": round(ndcg10, 4),
                    "MRR@10": round(mrr10, 4),
                    "HR@20": round(hr20, 4),
                    "NDCG@20": round(ndcg20, 4),
                    "train_time": round(train_time, 1),
                }

                print(f"  HR@10={hr10:.4f}, NDCG@10={ndcg10:.4f}, MRR@10={mrr10:.4f}")

                # 保存已训练模型（用于ensemble）
                if hasattr(model, 'user_positives') or model.name == "Ensemble":
                    self.trained_models.append(model)

            except Exception as e:
                print(f"  ❌ {model.name} 训练失败: {e}")
                import traceback
                traceback.print_exc()

        # ---- 模型集成 ----
        if len(self.trained_models) >= 2:
            self._run_ensemble()

        # 输出对比结果
        self._print_comparison()

    def _run_ensemble(self):
        """运行模型集成"""
        print(f"\n{'='*50}")
        print(f"模型集成 (Ensemble)")
        print(f"{'='*50}")

        # 计算各模型在验证集上的NDCG@10作为权重
        model_scores = []
        for model in self.trained_models:
            try:
                ndcg = model.evaluate_ndcg(self.data["val"], k=10)
                model_scores.append((model, ndcg))
            except Exception:
                continue

        # 取Top-5模型做ensemble
        model_scores.sort(key=lambda x: x[1], reverse=True)
        top_models = model_scores[:5]

        if len(top_models) < 2:
            print("  集成模型不足，跳过")
            return

        weights = [max(0.01, score) for _, score in top_models]
        model_list = [(m, m.name) for m, _ in top_models]

        print(f"  参与集成的模型:")
        for (_, name), w in zip(model_list, weights):
            print(f"    {name}: 权重={w:.4f}")

        ensemble = EnsembleRecommender(model_list, weights)

        # 评估ensemble
        hr10 = ensemble.evaluate_hit_rate(self.data["test"], k=10)
        ndcg10 = ensemble.evaluate_ndcg(self.data["test"], k=10)
        mrr10 = ensemble.evaluate_mrr(self.data["test"], k=10)
        hr20 = ensemble.evaluate_hit_rate(self.data["test"], k=20)
        ndcg20 = ensemble.evaluate_ndcg(self.data["test"], k=20)

        self.results["Ensemble"] = {
            "HR@10": round(hr10, 4),
            "NDCG@10": round(ndcg10, 4),
            "MRR@10": round(mrr10, 4),
            "HR@20": round(hr20, 4),
            "NDCG@20": round(ndcg20, 4),
            "train_time": 0.0,
        }

        print(f"  Ensemble: HR@10={hr10:.4f}, NDCG@10={ndcg10:.4f}, MRR@10={mrr10:.4f}")

    def _print_comparison(self):
        """打印模型对比结果"""
        print("\n" + "=" * 75)
        print("模型对比结果汇总")
        print("=" * 75)

        header = f"{'模型':<22} {'HR@10':>8} {'NDCG@10':>8} {'MRR@10':>8} {'HR@20':>8} {'时间(s)':>8}"
        print(header)
        print("-" * 75)

        for name, metrics in self.results.items():
            print(f"{name:<22} {metrics['HR@10']:>8.4f} {metrics['NDCG@10']:>8.4f} "
                  f"{metrics['MRR@10']:>8.4f} {metrics['HR@20']:>8.4f} {metrics['train_time']:>8.1f}")

        print("-" * 75)

        # 找出最佳模型
        best_ndcg = max(self.results.items(), key=lambda x: x[1]["NDCG@10"])
        best_hr = max(self.results.items(), key=lambda x: x[1]["HR@10"])
        best_mrr = max(self.results.items(), key=lambda x: x[1]["MRR@10"])
        print(f"\n🏆 最佳 HR@10: {best_hr[0]} = {best_hr[1]['HR@10']:.4f}")
        print(f"🏆 最佳 NDCG@10: {best_ndcg[0]} = {best_ndcg[1]['NDCG@10']:.4f}")
        print(f"🏆 最佳 MRR@10: {best_mrr[0]} = {best_mrr[1]['MRR@10']:.4f}")

        # 检查是否达到40%目标
        all_pass = True
        for metric in ['HR@10', 'NDCG@10', 'MRR@10']:
            best_val = max(r[metric] for r in self.results.values())
            status = "✅" if best_val >= 0.40 else "❌"
            if best_val < 0.40:
                all_pass = False
            print(f"{status} 最佳 {metric}: {best_val:.4f} {'(达标)' if best_val >= 0.40 else '(未达标，需≥0.40)'}")

        if all_pass:
            print("\n🎉 所有指标均已达到40%目标！")
        else:
            print("\n⚠️ 部分指标尚未达标，可能需要进一步调参")

    def save_results(self, path=None):
        """保存实验结果"""
        if path is None:
            path = os.path.join(MODEL_DIR, "experiment_results.json")
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        print(f"\n实验结果已保存至: {path}")


def run_experiment(preprocessed_data):
    """便捷函数：一键运行所有实验"""
    runner = ExperimentRunner(preprocessed_data)
    runner.run_all()
    runner.save_results()
    return runner.results
