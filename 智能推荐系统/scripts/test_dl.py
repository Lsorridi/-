"""Quick test for deep learning models"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tensorflow as tf
print(f'TensorFlow {tf.__version__} loaded OK')

from src.data_generator import NewsDataGenerator
from src.preprocessing import RecommendationPreprocessor
from src.models import NeuralCollaborativeFiltering, DeepFM

# Generate small dataset
print("Generating data...")
gen = NewsDataGenerator(seed=42)
users, items, interactions = gen.generate()

print("Preprocessing...")
preprocessor = RecommendationPreprocessor()
data = preprocessor.fit_transform(users, items, interactions)

# Test NCF
print("\n[1/2] Testing NCF...")
ncf = NeuralCollaborativeFiltering(
    n_users=data["n_users"],
    n_items=data["n_items"],
    embedding_dim=16,
    gmf_layers=[32, 16],
    mlp_layers=[64, 32, 16],
    fusion_layers=[32, 16],
    epochs=5,
    batch_size=256,
)
ncf.train(data["train"])
hr = ncf.evaluate_hit_rate(data["test"], k=10)
ndcg = ncf.evaluate_ndcg(data["test"], k=10)
print(f"  NCF HR@10={hr:.4f}, NDCG@10={ndcg:.4f}")

# Test DeepFM
print("\n[2/2] Testing DeepFM...")
deepfm = DeepFM(
    n_users=data["n_users"],
    n_items=data["n_items"],
    embedding_dim=8,
    deep_layers=[64, 32],
    epochs=5,
    batch_size=512,
)
deepfm.train(data["train"])
hr = deepfm.evaluate_hit_rate(data["test"], k=10)
ndcg = deepfm.evaluate_ndcg(data["test"], k=10)
print(f"  DeepFM HR@10={hr:.4f}, NDCG@10={ndcg:.4f}")

print("\nAll deep learning tests passed!")
