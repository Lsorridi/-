from .base import BaseRecommender
from .collaborative import UserCF, ItemCF
from .matrix_factorization import LatentFactorModel
from .content_based import ContentBasedRecommender

# LightGBM模型
try:
    from .lightgbm_ranker import LightGBMRanker
except ImportError:
    LightGBMRanker = None

# 深度学习模型的导入是惰性的——避免没有安装TensorFlow时导入失败
try:
    from .ncf import NeuralCollaborativeFiltering
    from .deepfm import DeepFM
except ImportError as e:
    NeuralCollaborativeFiltering = None
    DeepFM = None
    _TF_MISSING = str(e)
