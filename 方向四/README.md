# 方向四：基于图嵌入表示（Graph Embedding）的预处理（侧重隐式特征挖掘）

## 📌 设计意图

传统的手工拓扑特征（度数、中心性、PageRank 等）虽然直观，但可能无法捕获复杂的**深层非线性关系**。通过图嵌入算法（Node2Vec）将异质图中的每个节点转化为**低维稠密向量**，可以在大规模网络中更全面地刻画节点的结构角色，便于：

- 🔍 在嵌入空间中快速发现**异常离群节点**
- 🎨 使用 UMAP / t-SNE 将高维图结构降维到 2D 可视化
- 🤖 将嵌入向量作为 ML 模型的输入特征

---

## 🧠 核心原理

### Node2Vec 的思想

```
原图 (节点+边)          随机游走序列              向量空间
                      
  A ── B ── C      ["A", "B", "C", "D"]      A → [0.12, -0.34, ...]
  │    │    │       ["B", "A", "E", "F"]      B → [0.45,  0.21, ...]
  E    F    D       ["C", "B", "F", "G"]      C → [-0.11, 0.08, ...]
                     ...                       ...
                          ↓                          ↓
                    Skip-gram 训练           相似结构的节点
                   (Word2Vec 思想)          向量距离更近
```

### p 和 q 参数的作用

| 参数 | 含义 | 大值效果 | 小值效果 |
|------|------|----------|----------|
| `p` | Return — 返回上一节点的概率 | 避免回溯，偏 BFS | 允许回溯，局部探索 |
| `q` | In-out — 向外探索的概率 | 偏 BFS（结构等价） | **偏 DFS（同质社区）** |

> 对于 IUU 捕鱼异常检测，设置 **q = 0.5**（偏向 DFS），能更好地追踪长链控股结构。

---

## 📊 处理流程

```
┌─────────────┐     ┌───────────────────┐     ┌───────────────────┐
│ clean_nodes  │     │                   │     │ 方案A: node2vec库  │
│ clean_links  │ ──▶ │ 加权同质图构建     │ ──▶ │ 方案B: gensim自定义 │
│              │     │ (BO权重×2)        │     │                   │
└─────────────┘     └───────────────────┘     └─────────┬─────────┘
                                                        │
                                                        ▼
                                              ┌───────────────────┐
                                              │ 节点嵌入向量        │
                                              │ (64维, float32)    │
                                              └─────────┬─────────┘
                                                        │
                      ┌─────────────────────┐           │
                      │ 属性特征提取          │           │
                      │ · revenue_omu       │           │
                      │ · is_offshore       │ ──▶ 拼接  │
                      │ · seafood_hits      │           │
                      └─────────────────────┘           │
                                                        ▼
                                              ┌───────────────────┐
                                              │ 融合特征 (67维)     │
                                              │ 结构 + 属性        │
                                              └───────────────────┘
```

---

## ⚙️ 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `EMBEDDING_DIM` | 64 | 嵌入向量维度 |
| `NUM_WALKS` | 10 | 每个节点的随机游走次数 |
| `WALK_LENGTH` | 30 | 每次游走的步数 |
| `P` | 1.0 | Return 参数 |
| `Q` | 0.5 | In-out 参数（< 1 偏 DFS，适合发现长链条） |
| `W2V_WINDOW` | 10 | Word2Vec 上下文窗口 |
| `W2V_EPOCHS` | 20 | 训练轮数 |

---

## 🚀 使用方法

### 安装依赖

```bash
# 方案A（推荐，更快）
pip install node2vec

# 方案B（备选）
pip install gensim networkx

# 基础依赖
pip install pandas numpy
```

### 运行方向四

```bash
cd D:\final_vis\方向四
python graph_embedding.py
```

### 输入

| 文件 | 来源 |
|------|------|
| `clean_nodes.json` | `preprocessing/output/` |
| `clean_links.json` | `preprocessing/output/` |

### 输出文件

| 文件 | 内容 | 用途 |
|------|------|------|
| `output/node_embeddings.csv` | 所有节点的 64 维嵌入 | t-SNE / UMAP 降维可视化 |
| `output/fused_features.csv` | 融合特征 (64 + 3 维) | ML 异常检测模型输入 |
| `output/company_embeddings.csv` | 仅公司实体的嵌入 | 聚焦公司聚类分析 |
| `output/embedding_info.json` | 嵌入元信息 | 记录配置参数 |

---

## 📈 技术栈

- **Python 3.9+**
- **NetworkX** — 图结构与随机游走
- **node2vec** (推荐) 或 **gensim** — Word2Vec 向量化
- **NumPy / Pandas** — 数据处理

---

## 💡 后续分析建议

### UMAP 降维可视化

```python
import pandas as pd
import umap
import matplotlib.pyplot as plt

# 加载嵌入
emb = pd.read_csv("output/node_embeddings.csv", index_col=0)
emb_cols = [c for c in emb.columns if c.startswith("emb_")]

# 降维
reducer = umap.UMAP(n_components=2, random_state=42)
coords = reducer.fit_transform(emb[emb_cols])

# 可视化
plt.figure(figsize=(12, 10))
plt.scatter(coords[:, 0], coords[:, 1], s=1, alpha=0.5)
plt.title("Node2Vec Embedding → UMAP 2D Projection")
plt.show()
```

### 异常检测（基于嵌入的离群点检测）

```python
from sklearn.neighbors import LocalOutlierFactor

lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
outlier_labels = lof.fit_predict(fused_features)
# outlier_labels == -1 → 异常候选
```

### 相似企业查询

```python
from sklearn.metrics.pairwise import cosine_similarity

# 找到与某可疑公司最相似的 10 家企业
target_idx = company_embeddings.index.get_loc("某公司名")
sims = cosine_similarity([company_embeddings.iloc[target_idx]], company_embeddings)
top10_idx = sims[0].argsort()[-11:-1][::-1]
```

---

## 🔗 与其他方向的关系

| 方向 | 关系 |
|------|------|
| 方向一（图拓扑） | 方向四的嵌入是方向一拓扑特征的**隐式补充**，两者可拼接使用 |
| 方向二（特征工程） | 方向二的属性特征表可与方向四嵌入水平拼接形成融合特征 |
| 方向三（实体消歧） | 方向三清理后的图可获得更准确的嵌入（无重复节点干扰） |

> **推荐组合**：方向三（清洗） → 方向二（属性特征）+ 方向四（嵌入）→ 融合特征 → ML 异常检测
