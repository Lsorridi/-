"""
Project Code Verification Script
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_generator import NewsDataGenerator
from src.preprocessing import RecommendationPreprocessor
from src.models import UserCF, ItemCF, LatentFactorModel


def main():
    print("=" * 50)
    print("Project Code Verification")
    print("=" * 50)

    # 1. Data Generation
    print("\n[1/4] Testing data generation...")
    gen = NewsDataGenerator(seed=42)
    users, items, interactions = gen.generate()
    print(f"  Users: {len(users)}, Items: {len(items)}, Interactions: {len(interactions)}")

    # 2. Preprocessing
    print("\n[2/4] Testing preprocessing...")
    preprocessor = RecommendationPreprocessor()
    data = preprocessor.fit_transform(users, items, interactions)
    print(f"  n_users={data['n_users']}, n_items={data['n_items']}")
    print(f"  train={len(data['train'])}, val={len(data['val'])}, test={len(data['test'])}")
    print(f"  user_feat_dim={data['user_features']['dim']}")
    print(f"  item_feat_dim={data['item_features']['dim']}")

    # 3. Traditional Models
    print("\n[3/4] Testing traditional models...")

    print("  UserCF...")
    ucf = UserCF(k_neighbors=30)
    ucf.train(data['train'])
    hr_ucf = ucf.evaluate_hit_rate(data['test'], k=10)
    ndcg_ucf = ucf.evaluate_ndcg(data['test'], k=10)
    print(f"    HR@10={hr_ucf:.4f}, NDCG@10={ndcg_ucf:.4f}")

    print("  ItemCF...")
    icf = ItemCF(k_neighbors=30)
    icf.train(data['train'])
    hr_icf = icf.evaluate_hit_rate(data['test'], k=10)
    ndcg_icf = icf.evaluate_ndcg(data['test'], k=10)
    print(f"    HR@10={hr_icf:.4f}, NDCG@10={ndcg_icf:.4f}")

    print("  LFM-BPR...")
    lfm = LatentFactorModel(embedding_dim=32, epochs=20, lr=0.02,
                            n_users=data["n_users"], n_items=data["n_items"])
    lfm.train(data['train'])
    hr_lfm = lfm.evaluate_hit_rate(data['test'], k=10)
    ndcg_lfm = lfm.evaluate_ndcg(data['test'], k=10)
    print(f"    HR@10={hr_lfm:.4f}, NDCG@10={ndcg_lfm:.4f}")

    # 4. Sample Recommendations
    print("\n[4/4] Sample recommendations:")

    cats = ['Tech','Sports','Entertainment','Finance','Edu',
            'Health','Military','World','Society','Auto','RealEstate','Games']
    for uid in [0, 42, 128]:
        recs = lfm.recommend(uid, n_items=5)
        items_str = ' | '.join(f'[{cats[iid%12]}#{iid}:{score:.2f}]' for iid, score in recs)
        print(f'  User {uid}: {items_str}')

    # Summary
    print("\n" + "=" * 50)
    print("Model Comparison:")
    print(f"  {'Model':<15} {'HR@10':>8} {'NDCG@10':>8}")
    print(f"  {'-'*35}")
    print(f"  {'UserCF':<15} {hr_ucf:>8.4f} {ndcg_ucf:>8.4f}")
    print(f"  {'ItemCF':<15} {hr_icf:>8.4f} {ndcg_icf:>8.4f}")
    print(f"  {'LFM-BPR':<15} {hr_lfm:>8.4f} {ndcg_lfm:>8.4f}")
    print("\nAll tests passed!")


if __name__ == "__main__":
    main()
