"""
端到端推荐系统流程
==================
一键运行：数据生成 → 预处理 → 训练 → 评估 → 推荐演示

使用方法:
    python scripts/run_pipeline.py          # 运行所有模型
    python scripts/run_pipeline.py --quick   # 快速模式（只用轻量模型）
    python scripts/run_pipeline.py --demo    # 演示模式（生成推荐样例）
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from src.data_generator import NewsDataGenerator
from src.preprocessing import RecommendationPreprocessor
from src.train import run_experiment


def main():
    parser = argparse.ArgumentParser(description="新闻推荐系统 - 端到端流程")
    parser.add_argument("--quick", action="store_true", help="快速模式（仅传统模型）")
    parser.add_argument("--demo", action="store_true", help="演示模式")
    args = parser.parse_args()

    print("╔══════════════════════════════════════════════════════╗")
    print("║  智能新闻推荐系统 (Intelligent News Recommender)    ║")
    print("║  Intelligent Science & Technology Project           ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()

    # ====== Step 1: 数据生成 ======
    print("📦 Phase 1/4: 数据生成")
    generator = NewsDataGenerator(seed=42)
    users, items, interactions = generator.generate()

    # ====== Step 2: 数据预处理 ======
    print("\n🔧 Phase 2/4: 数据预处理")
    preprocessor = RecommendationPreprocessor()
    data = preprocessor.fit_transform(users, items, interactions)

    # ====== Step 3: 训练与评估 ======
    print("\n🚀 Phase 3/4: 模型训练与评估")
    results = run_experiment(data)

    # ====== Step 4: 演示推荐 ======
    if args.demo:
        print("\n🎯 Phase 4/4: 推荐演示")
        demo_recommendations(data, results)

    print("\n✅ 流程完成！")
    return results


def demo_recommendations(data, results):
    """展示推荐效果"""
    from src.models import LatentFactorModel
    from src.config import LFMConfig

    print("\n--- 训练演示模型 ---")
    demo_model = LatentFactorModel(
        embedding_dim=64,
        loss_type='bpr',
        lr=0.01,
        lambda_reg=0.01,
        epochs=30,
    )
    demo_model.train(data["train"])
    demo_model.user_positives = {}
    for r in data["train"]:
        if r["uid"] not in demo_model.user_positives:
            demo_model.user_positives[r["uid"]] = set()
        demo_model.user_positives[r["uid"]].add(r["iid"])

    # 打印推荐样例
    sample_users = list(set(r["uid"] for r in data["test"]))[:5]

    category_names = ["科技", "体育", "娱乐", "财经", "教育",
                      "健康", "军事", "国际", "社会", "汽车",
                      "房产", "游戏"]

    for uid in sample_users:
        print(f"\n用户 #{uid}:")
        # 历史交互（最近5条）
        user_train = [r for r in data["train"] if r["uid"] == uid]
        user_train.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        print(f"  历史浏览: ", end="")
        for r in user_train[:5]:
            cat = category_names[r["iid"] % 12]
            print(f"[{cat}#{r['iid']}]", end=" ")
        print()

        # 推荐结果
        recs = demo_model.recommend(uid, n_items=5)
        print(f"  推荐结果: ", end="")
        for iid, score in recs:
            cat = category_names[iid % 12]
            print(f"[{cat}#{iid}:{score:.3f}]", end=" ")
        print()

        # 实际测试集中的物品
        user_test = [r for r in data["test"] if r["uid"] == uid]
        if user_test:
            print(f"  实际点击: ", end="")
            for r in user_test[:3]:
                cat = category_names[r["iid"] % 12]
                print(f"[{cat}#{r['iid']}]", end=" ")
            print()
            # 检查命中
            rec_ids = set(r[0] for r in recs)
            test_ids = set(r["iid"] for r in user_test)
            hits = rec_ids & test_ids
            print(f"  ✅ 命中: {len(hits)}/{len(test_ids)} = {len(hits)/len(test_ids):.1%}")


if __name__ == "__main__":
    main()
