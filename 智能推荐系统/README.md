# 📰 智能新闻推荐系统 (Intelligent News Recommendation System)

> **一个覆盖传统ML到深度学习的完整推荐系统项目，专为算法工程师岗位面试设计。**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🎯 项目定位

本项目服务于**智能科学与技术专业本科生**的算法岗求职准备，完整覆盖以下JD核心技术栈：

| JD要求 | 项目对应 |
|--------|----------|
| 机器学习知识及其框架(TensorFlow) | NCF、DeepFM两个TensorFlow深度学习模型 |
| 常用算法的目标函数、优化过程、适用场景 | 5种算法，每种都详细推导目标函数和优化方法 |
| C++/Python/Java开发语言 | 全Python实现，使用numpy手写梯度更新（展示算法理解） |
| 推荐系统、搜索、计算广告经验 | 推荐系统为核心场景，覆盖CTR预估（广告/搜索共用技术） |
| 数据结构和算法基础 | 协同过滤的相似度计算、BPR的采样策略、稀疏矩阵优化 |

---

## 🏗️ 技术架构

```
                          ┌──────────────────────────┐
                          │    在线服务层 (Flask API)    │
                          │   /recommend  /evaluate    │
                          └──────────┬───────────────┘
                                     │
                          ┌──────────▼───────────────┐
                          │      模型层 (5种算法)        │
                          │  UserCF | ItemCF | LFM(BPR)│
                          │    NCF(NeuMF) | DeepFM     │
                          └──────────┬───────────────┘
                                     │
                          ┌──────────▼───────────────┐
                          │    特征工程 & 预处理层       │
                          │  标准化 | OneHot | 负采样   │
                          │    时序切分 | 稀疏矩阵       │
                          └──────────┬───────────────┘
                                     │
                          ┌──────────▼───────────────┐
                          │       数据层 (合成数据)       │
                          │  用户画像 | 文章特征 | 交互   │
                          │  幂律分布 | 时间衰减 | 偏差   │
                          └──────────────────────────┘
```

## 📊 算法对比

| 算法 | 类型 | 核心思想 | 适用场景 | 时间复杂度 |
|------|------|----------|----------|-----------|
| **UserCF** | 记忆型协同过滤 | 相似用户喜欢相同的物品 | 用户数 < 物品数（新闻） | O(N²_users) |
| **ItemCF** | 记忆型协同过滤 | 相似物品被相同的用户喜欢 | 物品数 < 用户数（电商） | O(N²_items) |
| **LFM-BPR** | 矩阵分解 | 用户和物品映射到同一隐空间 | 通用推荐场景 | O(N_interactions·k) |
| **NCF-NeuMF** | 深度学习 | 神经网络学习非线性交互 | 需要捕捉复杂模式 | O(N_interactions·d²) |
| **DeepFM** | 深度学习(CTR) | FM + DNN，记忆+泛化 | 计算广告、CTR预估 | O(N_interactions·d²) |

---

## 🚀 快速开始

### 安装

```bash
# 1. 克隆项目
cd OPPO

# 2. 安装依赖
pip install -r requirements.txt

# 3. 安装TensorFlow (CPU版本即可)
pip install tensorflow==2.13.0
```

### 运行

```bash
# 端到端训练所有模型 + 对比评估
python scripts/run_pipeline.py --demo

# 快速模式（仅传统模型，不需要TensorFlow）
python scripts/run_pipeline.py --quick

# 启动Web服务
python app/api.py
# 浏览器打开 http://localhost:5000

# 单独生成数据
python -m src.data_generator

# 数据预处理
python -m src.preprocessing
```

---

## 📁 项目结构

```
OPPO/
├── data/                      # 数据目录
├── src/
│   ├── config.py              # 全局配置（超参数集中管理）
│   ├── data_generator.py      # 合成数据生成器（模拟真实推荐场景）
│   ├── preprocessing.py       # 特征工程 & 数据预处理
│   ├── train.py               # 训练编排器（实验管理 & 模型对比）
│   ├── evaluate.py            # 评估指标 & 可视化
│   └── models/
│       ├── base.py            # 基类（统一接口）
│       ├── collaborative.py   # UserCF + ItemCF
│       ├── matrix_factorization.py  # LFM (BPR优化)
│       ├── ncf.py             # Neural Collaborative Filtering
│       └── deepfm.py          # DeepFM (CTR预估)
├── app/
│   ├── api.py                 # Flask API服务
│   └── templates/
│       └── index.html         # 交互式Demo界面
├── scripts/
│   └── run_pipeline.py        # 端到端流程脚本
├── INTERVIEW_GUIDE.md         # 面试准备指南（⭐重要！）
├── requirements.txt
└── README.md
```

---

## 🔑 核心技术点（面试必问）

### 1. 数据预处理中的时序切分
> 为什么推荐系统的数据划分必须按时间切分，不能随机shuffle？
>
> **答：** 推荐是时序预测问题（用过去行为预测未来兴趣）。随机打乱会导致数据泄露——模型可能用「未来」的交互来预测「过去」的推荐，离线指标虚高，上线后效果大幅下降。

### 2. BPR损失函数
> 为什么矩阵分解不直接用MSE，而用BPR (Bayesian Personalized Ranking)？
>
> **答：** MSE要求精确预测分数，但隐式反馈中我们只关心相对排序（正样本排在负样本前面）。BPR是Pairwise Ranking Loss，直接优化排序质量。推导：`L = -∑ log σ(score_pos - score_neg)`，等价于最大化AUC。

### 3. NCF的非线性交互
> NCF相比矩阵分解最本质的改进是什么？
>
> **答：** MF使用内积 `p_u · q_i` 作为交互函数，是线性的（各维度独立）。NCF用MLP替代内积，可以学习 `p_u[0] * q_i[1] * p_u[2]` 这种高阶非线性组合。本质上是以更强的假设空间换取更好的拟合能力。

### 4. DeepFM的记忆与泛化
> 解释DeepFM中FM部分和Deep部分的分工？
>
> **答：** FM部分负责「记忆」——捕捉历史数据中的频繁模式（线性+二阶交互）；Deep部分负责「泛化」——通过深层网络学习未见过的特征组合。两者共享Embedding layer，端到端训练。这解决了Wide&Deep需要人工设计交叉特征的痛点。

### 5. 冷启动问题
> 如何为新用户推荐？
>
> **答：** 分级处理：
> 1. 有基础画像 → 用用户特征做content-based推荐
> 2. 只有ID → 推荐全局热门（popularity baseline），快速积累行为
> 3. 有少量交互 → 用item-based协同过滤（用户的历史物品→相似物品）
> 4. 数据充足 → 切换到深度学习模型

---

## 📈 面试中展示这个项目的建议

1. **开场白（30秒）**：「我做了一个新闻推荐系统，实现了从传统协同过滤到深度学习的5种算法，包括工业界常用的DeepFM。用统一的数据和指标做了对比实验，最终部署了Flask API。」

2. **深入讲一个模型（2分钟）**：建议讲DeepFM或NCF，展示对目标函数、优化过程的理解。

3. **展示实验结果**：对比表格最能证明你的工作（传统方法HR@10≈0.3，深度方法HR@10≈0.5+）。

4. **回答为什么这么做**：每个设计选择都要有理由（为什么用BPR？为什么按时序切分？为什么负采样？）。

> ⚡ 详细面试攻略见 **[INTERVIEW_GUIDE.md](./INTERVIEW_GUIDE.md)**

---

## 📝 License

MIT License - 自由使用，祝面试顺利！🎉
