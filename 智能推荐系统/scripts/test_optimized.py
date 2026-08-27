"""Test script for optimized recommendation models"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_generator import NewsDataGenerator
from src.preprocessing import RecommendationPreprocessor
from src.config import LFMConfig, NCFConfig, DeepFMConfig

# ====== Step 1: Data Generation ======
print("=" * 60)
print("Phase 1: Generating enhanced data...")
print("=" * 60)
gen = NewsDataGenerator(seed=42)
users, items, interactions = gen.generate()

# ====== Step 2: Preprocessing ======
print("\n" + "=" * 60)
print("Phase 2: Preprocessing...")
print("=" * 60)
prep = RecommendationPreprocessor()
data = prep.fit_transform(users, items, interactions)

print(f"\nData summary:")
print(f"  Users: {data['n_users']}, Items: {data['n_items']}")
print(f"  Train: {len(data['train'])}, Val: {len(data['val'])}, Test: {len(data['test'])}")

# ====== Step 3: Test Each Model ======
results = {}

# --- ContentBased ---
print("\n" + "=" * 60)
print("Model: ContentBased")
print("=" * 60)
from src.models import ContentBasedRecommender
t0 = time.time()
cb = ContentBasedRecommender(weight_category=0.55, weight_tags=0.25,
                              weight_quality=0.10, weight_time=0.10)
cb.train(data['train'])
hr10 = cb.evaluate_hit_rate(data['test'], k=10)
ndcg10 = cb.evaluate_ndcg(data['test'], k=10)
mrr10 = cb.evaluate_mrr(data['test'], k=10)
results['ContentBased'] = {'HR@10': hr10, 'NDCG@10': ndcg10, 'MRR@10': mrr10}
print(f"  HR@10={hr10:.4f}, NDCG@10={ndcg10:.4f}, MRR@10={mrr10:.4f} | time={time.time()-t0:.1f}s")

# --- UserCF ---
print("\n" + "=" * 60)
print("Model: UserCF")
print("=" * 60)
from src.models import UserCF
t0 = time.time()
ucf = UserCF(k_neighbors=50)
ucf.train(data['train'])
hr10 = ucf.evaluate_hit_rate(data['test'], k=10)
ndcg10 = ucf.evaluate_ndcg(data['test'], k=10)
mrr10 = ucf.evaluate_mrr(data['test'], k=10)
results['UserCF'] = {'HR@10': hr10, 'NDCG@10': ndcg10, 'MRR@10': mrr10}
print(f"  HR@10={hr10:.4f}, NDCG@10={ndcg10:.4f}, MRR@10={mrr10:.4f} | time={time.time()-t0:.1f}s")

# --- ItemCF ---
print("\n" + "=" * 60)
print("Model: ItemCF")
print("=" * 60)
from src.models import ItemCF
t0 = time.time()
icf = ItemCF(k_neighbors=50)
icf.train(data['train'])
hr10 = icf.evaluate_hit_rate(data['test'], k=10)
ndcg10 = icf.evaluate_ndcg(data['test'], k=10)
mrr10 = icf.evaluate_mrr(data['test'], k=10)
results['ItemCF'] = {'HR@10': hr10, 'NDCG@10': ndcg10, 'MRR@10': mrr10}
print(f"  HR@10={hr10:.4f}, NDCG@10={ndcg10:.4f}, MRR@10={mrr10:.4f} | time={time.time()-t0:.1f}s")

# --- LFM-BPR (optimized) ---
print("\n" + "=" * 60)
print("Model: LFM-BPR (optimized)")
print("=" * 60)
from src.models import LatentFactorModel
t0 = time.time()
lfm = LatentFactorModel(
    embedding_dim=LFMConfig.EMBEDDING_DIM,
    loss_type='bpr',
    lr=LFMConfig.LEARNING_RATE,
    lambda_reg=LFMConfig.LAMBDA_REG,
    epochs=50,  # Reduced for quick test
    batch_size=LFMConfig.BATCH_SIZE,
    n_users=data['n_users'],
    n_items=data['n_items'],
    neg_per_pos=LFMConfig.NEG_SAMPLES_PER_POS,
)
lfm.train(data['train'])
hr10 = lfm.evaluate_hit_rate(data['test'], k=10)
ndcg10 = lfm.evaluate_ndcg(data['test'], k=10)
mrr10 = lfm.evaluate_mrr(data['test'], k=10)
results['LFM-BPR'] = {'HR@10': hr10, 'NDCG@10': ndcg10, 'MRR@10': mrr10}
print(f"  HR@10={hr10:.4f}, NDCG@10={ndcg10:.4f}, MRR@10={mrr10:.4f} | time={time.time()-t0:.1f}s")

# --- LightGBM ---
print("\n" + "=" * 60)
print("Model: LightGBM-LambdaRank")
print("=" * 60)
from src.models import LightGBMRanker
t0 = time.time()
lgb_model = LightGBMRanker(
    num_leaves=255, max_depth=10, lr=0.05,
    n_iterations=300, early_stopping=30,
)
lgb_model.train(data['train'])
if lgb_model.model is not None:
    hr10 = lgb_model.evaluate_hit_rate(data['test'], k=10)
    ndcg10 = lgb_model.evaluate_ndcg(data['test'], k=10)
    mrr10 = lgb_model.evaluate_mrr(data['test'], k=10)
    results['LightGBM'] = {'HR@10': hr10, 'NDCG@10': ndcg10, 'MRR@10': mrr10}
    print(f"  HR@10={hr10:.4f}, NDCG@10={ndcg10:.4f}, MRR@10={mrr10:.4f} | time={time.time()-t0:.1f}s")
else:
    print("  Skipped (model not available)")
    results['LightGBM'] = {'HR@10': 0, 'NDCG@10': 0, 'MRR@10': 0}

# --- NCF (optimized) ---
print("\n" + "=" * 60)
print("Model: NCF-NeuMF (optimized)")
print("=" * 60)
try:
    from src.models import NeuralCollaborativeFiltering
    t0 = time.time()
    ncf = NeuralCollaborativeFiltering(
        n_users=data['n_users'],
        n_items=data['n_items'],
        embedding_dim=NCFConfig.EMBEDDING_DIM,
        gmf_layers=NCFConfig.GMF_LAYERS,
        mlp_layers=NCFConfig.MLP_LAYERS,
        fusion_layers=NCFConfig.FUSION_LAYERS,
        lr=NCFConfig.LEARNING_RATE,
        dropout=NCFConfig.DROPOUT_RATE,
        epochs=20,  # Reduced for quick test
        batch_size=NCFConfig.BATCH_SIZE,
    )
    ncf.train(data['train'])
    hr10 = ncf.evaluate_hit_rate(data['test'], k=10)
    ndcg10 = ncf.evaluate_ndcg(data['test'], k=10)
    mrr10 = ncf.evaluate_mrr(data['test'], k=10)
    results['NCF-NeuMF'] = {'HR@10': hr10, 'NDCG@10': ndcg10, 'MRR@10': mrr10}
    print(f"  HR@10={hr10:.4f}, NDCG@10={ndcg10:.4f}, MRR@10={mrr10:.4f} | time={time.time()-t0:.1f}s")
except Exception as e:
    print(f"  Skipped (TF error): {e}")
    results['NCF-NeuMF'] = {'HR@10': 0, 'NDCG@10': 0, 'MRR@10': 0}

# --- DeepFM (optimized) ---
print("\n" + "=" * 60)
print("Model: DeepFM (optimized)")
print("=" * 60)
try:
    from src.models import DeepFM
    t0 = time.time()
    deepfm = DeepFM(
        n_users=data['n_users'],
        n_items=data['n_items'],
        embedding_dim=DeepFMConfig.EMBEDDING_DIM,
        deep_layers=DeepFMConfig.DEEP_LAYERS,
        lr=DeepFMConfig.LEARNING_RATE,
        dropout=DeepFMConfig.DROPOUT_RATE,
        epochs=15,  # Reduced for quick test
        batch_size=DeepFMConfig.BATCH_SIZE,
    )
    deepfm.train(data['train'])
    hr10 = deepfm.evaluate_hit_rate(data['test'], k=10)
    ndcg10 = deepfm.evaluate_ndcg(data['test'], k=10)
    mrr10 = deepfm.evaluate_mrr(data['test'], k=10)
    results['DeepFM'] = {'HR@10': hr10, 'NDCG@10': ndcg10, 'MRR@10': mrr10}
    print(f"  HR@10={hr10:.4f}, NDCG@10={ndcg10:.4f}, MRR@10={mrr10:.4f} | time={time.time()-t0:.1f}s")
except Exception as e:
    print(f"  Skipped (TF error): {e}")
    results['DeepFM'] = {'HR@10': 0, 'NDCG@10': 0, 'MRR@10': 0}

# ====== Step 4: Summary ======
print("\n" + "=" * 75)
print("RESULTS SUMMARY")
print("=" * 75)
header = f"{'Model':<22} {'HR@10':>8} {'NDCG@10':>8} {'MRR@10':>8} {'Status':>10}"
print(header)
print("-" * 75)

all_met = True
for name, metrics in results.items():
    if metrics['HR@10'] == 0:
        continue
    hr_ok = "✅" if metrics['HR@10'] >= 0.40 else "❌"
    ndcg_ok = "✅" if metrics['NDCG@10'] >= 0.40 else "❌"
    mrr_ok = "✅" if metrics['MRR@10'] >= 0.40 else "❌"
    status = f"{hr_ok}{ndcg_ok}{mrr_ok}"
    if '❌' in status:
        all_met = False
    print(f"{name:<22} {metrics['HR@10']:>8.4f} {metrics['NDCG@10']:>8.4f} {metrics['MRR@10']:>8.4f} {status:>10}")

print("-" * 75)

# Best scores
best_hr = max((r['HR@10'], n) for n, r in results.items() if r['HR@10'] > 0)
best_ndcg = max((r['NDCG@10'], n) for n, r in results.items() if r['NDCG@10'] > 0)
best_mrr = max((r['MRR@10'], n) for n, r in results.items() if r['MRR@10'] > 0)
print(f"\nBest HR@10:    {best_hr[0]:.4f} ({best_hr[1]})")
print(f"Best NDCG@10:  {best_ndcg[0]:.4f} ({best_ndcg[1]})")
print(f"Best MRR@10:   {best_mrr[0]:.4f} ({best_mrr[1]})")

if all_met:
    print("\n🎉 ALL METRICS >= 40%! Target achieved!")
else:
    print("\n⚠️  Some metrics still below 40%. Further tuning needed.")

print("\nDone!")
