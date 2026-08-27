"""Final comprehensive test of all optimized models"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from src.data_generator import NewsDataGenerator
from src.preprocessing import RecommendationPreprocessor
from src.train import ExperimentRunner

# Generate + Preprocess
print("=" * 60)
print("Phase 1-2: Data Generation + Preprocessing")
print("=" * 60)
gen = NewsDataGenerator(seed=42)
users, items, interactions = gen.generate()
prep = RecommendationPreprocessor()
data = prep.fit_transform(users, items, interactions)

# Add item_categories to item_features
data["item_features"]["item_categories"] = data["item_categories"]

# Run experiments
print("\n" + "=" * 60)
print("Phase 3: Model Training & Evaluation")
print("=" * 60)
runner = ExperimentRunner(data)
results = runner.run_all()
runner.save_results()

# Final check
print("\n" + "=" * 60)
print("TARGET CHECK: All metrics >= 40%?")
print("=" * 60)

for metric in ['HR@10', 'NDCG@10', 'MRR@10']:
    models_met = [(name, r[metric]) for name, r in results.items() if r[metric] >= 0.40]
    if models_met:
        print(f"  {metric}: {'✅' if models_met else '❌'} "
              f"Best = {max(r[metric] for r in results.values()):.4f} "
              f"({len(models_met)} models pass)")
    else:
        best_val = max(r[metric] for r in results.values())
        best_model = max(results.items(), key=lambda x: x[1][metric])
        print(f"  {metric}: ❌ Best = {best_val:.4f} ({best_model[0]})")
