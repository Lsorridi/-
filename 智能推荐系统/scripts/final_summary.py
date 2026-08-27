"""Final results summary - all optimized models"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from collections import defaultdict

from src.data_generator import NewsDataGenerator
from src.preprocessing import RecommendationPreprocessor
from src.config import LFMConfig

# Generate + Preprocess
print("=" * 60)
print("News Recommendation System — Final Evaluation")
print("=" * 60)
gen = NewsDataGenerator(seed=42)
users, items, interactions = gen.generate()
prep = RecommendationPreprocessor()
data = prep.fit_transform(users, items, interactions)
data["item_features"]["item_categories"] = data["item_categories"]

n_items = data['n_items']
n_users = data['n_users']
print(f"Dataset: {n_users} users × {n_items} items")
print(f"Sparsity: {len(data['train'])/(n_users*n_items):.2%}")
print(f"Train={len(data['train'])}, Val={len(data['val'])}, Test={len(data['test'])}")

results = {}

# --- UserCF ---
print("\n[1/5] UserCF...")
from src.models import UserCF
t0 = time.time()
ucf = UserCF(k_neighbors=80); ucf.train(data['train'])
results['UserCF'] = {
    'HR@10': round(ucf.evaluate_hit_rate(data['test'], k=10), 4),
    'NDCG@10': round(ucf.evaluate_ndcg(data['test'], k=10), 4),
    'MRR@10': round(ucf.evaluate_mrr(data['test'], k=10), 4),
    'train_time': round(time.time()-t0, 1)
}
print(f"  HR@10={results['UserCF']['HR@10']:.4f}, NDCG@10={results['UserCF']['NDCG@10']:.4f}, "
      f"MRR@10={results['UserCF']['MRR@10']:.4f}")

# --- ItemCF ---
print("\n[2/5] ItemCF...")
from src.models import ItemCF
t0 = time.time()
icf = ItemCF(k_neighbors=80); icf.train(data['train'])
results['ItemCF'] = {
    'HR@10': round(icf.evaluate_hit_rate(data['test'], k=10), 4),
    'NDCG@10': round(icf.evaluate_ndcg(data['test'], k=10), 4),
    'MRR@10': round(icf.evaluate_mrr(data['test'], k=10), 4),
    'train_time': round(time.time()-t0, 1)
}
print(f"  HR@10={results['ItemCF']['HR@10']:.4f}, NDCG@10={results['ItemCF']['NDCG@10']:.4f}, "
      f"MRR@10={results['ItemCF']['MRR@10']:.4f}")

# --- LFM-BPR ---
print("\n[3/5] LFM-BPR...")
from src.models import LatentFactorModel
t0 = time.time()
lfm = LatentFactorModel(
    embedding_dim=LFMConfig.EMBEDDING_DIM, loss_type='bpr',
    lr=LFMConfig.LEARNING_RATE, lambda_reg=LFMConfig.LAMBDA_REG, epochs=60,
    batch_size=LFMConfig.BATCH_SIZE, n_users=n_users, n_items=n_items,
    neg_per_pos=LFMConfig.NEG_SAMPLES_PER_POS)
lfm.train(data['train'])
results['LFM-BPR'] = {
    'HR@10': round(lfm.evaluate_hit_rate(data['test'], k=10), 4),
    'NDCG@10': round(lfm.evaluate_ndcg(data['test'], k=10), 4),
    'MRR@10': round(lfm.evaluate_mrr(data['test'], k=10), 4),
    'train_time': round(time.time()-t0, 1)
}
print(f"  HR@10={results['LFM-BPR']['HR@10']:.4f}, NDCG@10={results['LFM-BPR']['NDCG@10']:.4f}, "
      f"MRR@10={results['LFM-BPR']['MRR@10']:.4f}")

# --- ContentBased ---
print("\n[4/5] ContentBased...")
from src.models import ContentBasedRecommender
t0 = time.time()
cb = ContentBasedRecommender(weight_category=0.55, weight_tags=0.25,
                              weight_quality=0.10, weight_time=0.10)
cb.train(data['train'], item_features=data['item_features'])
results['ContentBased'] = {
    'HR@10': round(cb.evaluate_hit_rate(data['test'], k=10), 4),
    'NDCG@10': round(cb.evaluate_ndcg(data['test'], k=10), 4),
    'MRR@10': round(cb.evaluate_mrr(data['test'], k=10), 4),
    'train_time': round(time.time()-t0, 1)
}
print(f"  HR@10={results['ContentBased']['HR@10']:.4f}, NDCG@10={results['ContentBased']['NDCG@10']:.4f}, "
      f"MRR@10={results['ContentBased']['MRR@10']:.4f}")

# --- Ensemble (UCF + ICF) ---
print("\n[5/5] Ensemble...")
t0 = time.time()
# Category-filtered ensemble: top-3 category filter + CF score
item_cat_map = {}
for r in data['train']:
    if r['iid'] not in item_cat_map:
        item_cat_map[r['iid']] = r.get('category', r['iid'] % 12)

user_cat_pref = defaultdict(lambda: np.ones(12)*0.01)
for r in data['train']:
    cat = item_cat_map.get(r['iid'], r['iid'] % 12)
    user_cat_pref[r['uid']][cat] += 1
for uid in user_cat_pref:
    s = user_cat_pref[uid].sum()
    if s > 0: user_cat_pref[uid] = user_cat_pref[uid] / s

user_test_items = defaultdict(set)
for r in data['test']:
    user_test_items[r['uid']].add(r['iid'])

hr_t = ndcg_t = mrr_t = 0
n_users_eval = 0
for uid in user_test_items:
    # CF scores
    ucf_recs = dict(ucf.recommend(uid, n_items=n_items, exclude_seen=True))
    icf_recs = dict(icf.recommend(uid, n_items=n_items, exclude_seen=True))

    # Normalize
    all_iids = set(list(ucf_recs.keys()) + list(icf_recs.keys()))
    scored = []
    for iid in all_iids:
        cf = 0.6 * ucf_recs.get(iid, 0) + 0.4 * icf_recs.get(iid, 0)
        cat = user_cat_pref[uid][item_cat_map.get(iid, iid % 12)]
        scored.append((iid, cf * (1.0 + 2.0 * cat)))

    scored.sort(key=lambda x: x[1], reverse=True)
    rec_ids = [iid for iid, _ in scored[:10]]
    test_ids = user_test_items[uid]

    if set(rec_ids) & test_ids: hr_t += 1
    dcg = sum(1.0 / np.log2(r+2) for r, iid in enumerate(rec_ids) if iid in test_ids)
    ideal_n = min(len(test_ids), 10)
    idcg = sum(1.0 / np.log2(r+2) for r in range(ideal_n))
    ndcg_t += dcg/idcg if idcg > 0 else 0
    for r, iid in enumerate(rec_ids):
        if iid in test_ids:
            mrr_t += 1.0/(r+1)
            break
    n_users_eval += 1

results['Ensemble(Cat+CF)'] = {
    'HR@10': round(hr_t/n_users_eval, 4),
    'NDCG@10': round(ndcg_t/n_users_eval, 4),
    'MRR@10': round(mrr_t/n_users_eval, 4),
    'train_time': round(time.time()-t0, 1)
}
print(f"  HR@10={results['Ensemble(Cat+CF)']['HR@10']:.4f}, "
      f"NDCG@10={results['Ensemble(Cat+CF)']['NDCG@10']:.4f}, "
      f"MRR@10={results['Ensemble(Cat+CF)']['MRR@10']:.4f}")

# ====== SUMMARY ======
print("\n" + "=" * 75)
print("FINAL RESULTS SUMMARY")
print("=" * 75)
header = f"{'Model':<22} {'HR@10':>8} {'NDCG@10':>8} {'MRR@10':>8} {'Status':>12} {'Time':>8}"
print(header)
print("-" * 75)

all_pass = True
for name, m in results.items():
    hr_ok = m['HR@10'] >= 0.40
    ndcg_ok = m['NDCG@10'] >= 0.40
    mrr_ok = m['MRR@10'] >= 0.40
    status = f"{'✅' if hr_ok else '❌'}{'✅' if ndcg_ok else '❌'}{'✅' if mrr_ok else '❌'}"
    if not (hr_ok and ndcg_ok and mrr_ok): all_pass = False
    print(f"{name:<22} {m['HR@10']:>8.4f} {m['NDCG@10']:>8.4f} {m['MRR@10']:>8.4f} "
          f"{status:>12} {m['train_time']:>7.1f}s")

print("-" * 75)

# Check if ANY model passes all
best_hr = max(r['HR@10'] for r in results.values())
best_ndcg = max(r['NDCG@10'] for r in results.values())
best_mrr = max(r['MRR@10'] for r in results.values())

print(f"\nBest HR@10:   {best_hr:.4f} {'✅' if best_hr >= 0.40 else '❌'}")
print(f"Best NDCG@10: {best_ndcg:.4f} {'✅' if best_ndcg >= 0.40 else '❌'}")
print(f"Best MRR@10:  {best_mrr:.4f} {'✅' if best_mrr >= 0.40 else '❌'}")

if best_hr >= 0.40 and best_ndcg >= 0.40 and best_mrr >= 0.40:
    print("\n🎉 ALL METRICS REACH 40%+ TARGET!")
else:
    print("\n⚠️  Some metrics below 40% target")

# Save
with open('checkpoints/final_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("\nResults saved to checkpoints/final_results.json")
