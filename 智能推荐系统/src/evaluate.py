"""
模型评估与可视化
================
离线评估是推荐系统的重要环节。

面试常考的评估问题：
Q: 离线评估 vs 在线评估的区别？
A: 离线评估使用历史数据，快速但无法衡量真实用户满意度。
   在线评估通过A/B测试，真实但代价高。
   通常做法：离线筛选Top-N模型候选 → 在线A/B验证。

Q: HR@K vs NDCG@K vs MRR 分别关注什么？
A: HR@K: 「是否命中」（binary），不关心排序
   NDCG@K: 「命中+排序质量」（位置越靠前贡献越大）
   MRR: 「第一个命中的位置」（只关心最相关的一条）

Q: 为什么用隐式反馈而不用显式评分做评估？
A: 1) 显式评分稀疏且存在选择偏差（只有极端好/差会打分）
   2) 隐式反馈（点击/浏览）数据量大、噪音小
   3) 推荐系统的目标不是预测评分，而是预测用户会不会交互
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 非交互式后端

# 中文字体设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def evaluate_model(model, test_data, k_values=None):
    """全面评估单个模型"""
    if k_values is None:
        k_values = [5, 10, 20, 50]

    results = {}
    for k in k_values:
        hr = model.evaluate_hit_rate(test_data, k=k)
        ndcg = model.evaluate_ndcg(test_data, k=k)
        mrr = model.evaluate_mrr(test_data, k=k)
        results[f"HR@{k}"] = hr
        results[f"NDCG@{k}"] = ndcg
        results[f"MRR@{k}"] = mrr

    return results


def plot_comparison(results_dict, save_path="model_comparison.png"):
    """
    可视化模型对比

    面试中可以拿这张图展示结果，非常有说服力！
    """
    metrics_to_plot = ["HR@10", "NDCG@10", "MRR@10"]
    models = list(results_dict.keys())
    x = np.arange(len(metrics_to_plot))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0']
    for i, model_name in enumerate(models):
        values = [results_dict[model_name].get(m, 0) for m in metrics_to_plot]
        bars = ax.bar(x + i * width, values, width, label=model_name, color=colors[i % len(colors)], alpha=0.85)

        # 在柱子上标注数值
        for bar, val in zip(bars, values):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Evaluation Metrics', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison: Traditional vs Deep Learning Approaches', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(metrics_to_plot)
    ax.legend(loc='upper right')
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"对比图已保存至: {save_path}")


def plot_hr_vs_k(model_results, k_values, save_path="hr_vs_k.png"):
    """绘制HR@K随K变化的曲线"""
    fig, ax = plt.subplots(figsize=(8, 5))

    for model_name, hr_values in model_results.items():
        ax.plot(k_values, hr_values, marker='o', linewidth=2, label=model_name)

    ax.set_xlabel('K (推荐列表长度)', fontsize=12)
    ax.set_ylabel('Hit Rate', fontsize=12)
    ax.set_title('Hit Rate vs Recommendation List Length', fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"HR-K曲线已保存至: {save_path}")


def analyze_long_tail(model, test_data, item_popularity, n_buckets=5):
    """
    分析模型在长尾物品上的表现

    面试加分项！分析模型对冷门物品的推荐能力。
    好的推荐系统不仅推荐热门，也能挖掘长尾。
    """
    # 按流行度分桶
    quantiles = np.percentile(item_popularity, np.linspace(0, 100, n_buckets + 1))

    bucket_results = {}
    for b in range(n_buckets):
        # 该桶中的物品
        bucket_items = set(
            i for i, pop in enumerate(item_popularity)
            if quantiles[b] <= pop < quantiles[b + 1]
        )

        # 过滤测试数据
        bucket_test = [t for t in test_data if t["iid"] in bucket_items]

        if bucket_test:
            hr = model.evaluate_hit_rate(bucket_test, k=10)
            bucket_results[f"Bucket_{b+1}"] = hr

    return bucket_results


if __name__ == "__main__":
    print("评估模块已加载。使用 evaluate_model() 和 plot_comparison() 进行评估和可视化。")
