"""
推荐系统API服务
================
基于Flask的轻量级推荐服务，演示模型在线serving。

面试常问：
Q: 离线训练和在线服务的流程是怎样的？
A: 离线：用历史数据训练模型，产出用户/物品Embedding
   在线：根据用户ID查询Embedding → 检索候选集 → 排序 → 返回Top-N
   工业界通常分为：召回层(recall, 粗排) → 排序层(ranking, 精排) → 重排层(re-ranking)

Q: 如何保证推荐服务的延迟和吞吐？
A: 1) 向量化检索（ANN如Faiss）代替全量计算
   2) 多级缓存（用户Embedding缓存、热门物品缓存）
   3) 异步预计算（离线算好每个用户的推荐结果）
   4) 模型蒸馏（大模型教小模型）

运行：
    python app/api.py
    然后访问 http://localhost:5000
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, render_template, request, jsonify
from src.data_generator import NewsDataGenerator
from src.preprocessing import RecommendationPreprocessor
from src.models import LatentFactorModel

app = Flask(__name__)

# 全局变量：在应用启动时加载模型
MODEL = None
PREPROCESSOR = None
DATA = None
CATEGORY_NAMES = ["科技", "体育", "娱乐", "财经", "教育",
                  "健康", "军事", "国际", "社会", "汽车",
                  "房产", "游戏"]


def init_model():
    """初始化数据并训练模型"""
    global MODEL, PREPROCESSOR, DATA

    print("正在初始化推荐系统...")

    # 生成数据
    gen = NewsDataGenerator(seed=42)
    users, items, interactions = gen.generate()

    # 预处理
    PREPROCESSOR = RecommendationPreprocessor()
    DATA = PREPROCESSOR.fit_transform(users, items, interactions)

    # 训练模型（使用LFM，速度快效果好）
    MODEL = LatentFactorModel(
        embedding_dim=64,
        loss_type='bpr',
        lr=0.01,
        lambda_reg=0.01,
        epochs=30,
    )
    MODEL.train(DATA["train"])
    # 让模型记住用户的正样本（用于排除已交互物品）
    MODEL.user_positives = {}
    for r in DATA["train"]:
        uid = r["uid"]
        if uid not in MODEL.user_positives:
            MODEL.user_positives[uid] = set()
        MODEL.user_positives[uid].add(r["iid"])

    print("推荐系统初始化完成！")


@app.route('/')
def index():
    """首页"""
    return render_template('index.html')


@app.route('/api/recommend/<int:user_id>')
def recommend(user_id):
    """推荐API

    GET /api/recommend/<user_id>?n=10
    """
    if MODEL is None:
        return jsonify({"error": "模型未初始化"}), 500

    n = request.args.get('n', 10, type=int)
    n = min(n, 50)  # 最多50个

    # 转换用户ID
    if user_id not in PREPROCESSOR.user_id_map:
        # 新用户（冷启动场景）
        new_uid = user_id % len(PREPROCESSOR.user_id_map)
    else:
        new_uid = PREPROCESSOR.user_id_map[user_id]

    recs = MODEL.recommend(new_uid, n_items=n)

    # 组装返回结果
    results = []
    for rank, (iid, score) in enumerate(recs, 1):
        original_iid = PREPROCESSOR.reverse_item_map.get(iid, iid)
        results.append({
            "rank": rank,
            "item_id": original_iid,
            "category": CATEGORY_NAMES[original_iid % len(CATEGORY_NAMES)],
            "score": round(score, 4),
        })

    return jsonify({
        "user_id": user_id,
        "recommendations": results,
    })


@app.route('/api/user/<int:user_id>/history')
def user_history(user_id):
    """获取用户历史"""
    if user_id not in PREPROCESSOR.user_id_map:
        return jsonify({"error": "用户不存在"}), 404

    uid = PREPROCESSOR.user_id_map[user_id]
    train_records = [r for r in DATA["train"] if r["uid"] == uid]

    history = []
    for r in train_records[-10:]:  # 最近10条
        original_iid = PREPROCESSOR.reverse_item_map.get(r["iid"], r["iid"])
        history.append({
            "item_id": original_iid,
            "category": CATEGORY_NAMES[original_iid % len(CATEGORY_NAMES)],
            "time": str(r.get("timestamp", "")),
        })

    return jsonify({
        "user_id": user_id,
        "history_count": len(train_records),
        "recent_history": history,
    })


@app.route('/api/stats')
def stats():
    """系统统计"""
    if DATA is None:
        return jsonify({"error": "数据未初始化"}), 500

    return jsonify({
        "n_users": DATA["n_users"],
        "n_items": DATA["n_items"],
        "n_train_interactions": len(DATA["train"]),
        "n_test_interactions": len(DATA["test"]),
        "model_name": MODEL.name if MODEL else "N/A",
    })


@app.route('/api/evaluate')
def evaluate_api():
    """评估API"""
    if MODEL is None:
        return jsonify({"error": "模型未初始化"}), 500

    hr10 = MODEL.evaluate_hit_rate(DATA["test"], k=10)
    ndcg10 = MODEL.evaluate_ndcg(DATA["test"], k=10)
    mrr10 = MODEL.evaluate_mrr(DATA["test"], k=10)

    return jsonify({
        "HR@10": round(hr10, 4),
        "NDCG@10": round(ndcg10, 4),
        "MRR@10": round(mrr10, 4),
    })


if __name__ == '__main__':
    init_model()
    app.run(host='0.0.0.0', port=5000, debug=True)
