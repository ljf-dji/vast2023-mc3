# 方向二：基于实体属性扁平化与特征工程的预处理（侧重相似度度量与聚类）

## 📌 设计意图

将异质知识图谱的关联关系和属性特征聚合到"公司"这一单一实体维度，构建**结构化的高维特征向量**，为后续的相似性分组（聚类）和降维（UMAP / t-SNE）可视化做准备。

在 VAST MC3 的任务中，最终目标是找出异常的渔业企业。传统的手工筛查效率太低，通过聚类可以将成千上万家企业自动分组——正常的聚在一起，异常的自成一类或成为离群点。

---

## 🧠 核心分析逻辑

```
                     ┌─────────────────────┐
 clean_nodes.json ──▶│ 缺失值 & 离群值处理   │
 clean_links.json ──▶│ (中位数填充 + 标记列) │
                     └─────────┬───────────┘
                               │
                               ▼
                     ┌─────────────────────┐
                     │ 对数变换（自动检测）   │
                     │ 对偏度>2.0的列做 log(1+x) 降偏态      │
                     └─────────┬───────────┘
                               │
                               ▼
                     ┌─────────────────────┐
                     │ 关系特征聚合          │
                     │ (in/out edges, BO)  │
                     └─────────┬───────────┘
                               │
                               ▼
                     ┌─────────────────────┐
                     │ 领域特征计算          │
                     │ (seafood, offshore) │
                     └─────────┬───────────┘
                               │
                               ▼
                     ┌─────────────────────┐
                     │ 独热编码 + 标准化     │
                     │ (One-Hot + Scaler)  │
                     └─────────┬───────────┘
                               │
                               ▼
                     ┌─────────────────────┐
                     │ 特征矩阵 (Company行) │──▶ K-Means / DBSCAN
                     │ 每行 = 一个公司      │──▶ UMAP / t-SNE 降维
                     └─────────────────────┘
```

---

## 📊 特征设计

### 数值特征（原始 + 变换）

| 特征 | 类型 | 说明 |
|------|------|------|
| `revenue_omu` | 连续 | 年收入（中位数填充缺失值） |
| `revenue_omu_log` | 连续 | 收入对数变换 log(1+x) |
| `seafood_score` | 连续 [0,1] | 产品描述中海产品关键词匹配度 |

### 关系聚合特征

| 特征 | 类型 | 说明 |
|------|------|------|
| `in_edge_count` | 整数 | 入边总数（指向此实体的关系） |
| `in_bo_count` | 整数 | 关联的受益所有人 (Beneficial Owner) 数量 |
| `in_contact_count` | 整数 | 关联的公司联系人 (Company Contacts) 数量 |
| `out_edge_count` | 整数 | 出边总数（此实体指出去的关系） |
| `total_relationship_count` | 整数 | 总关系数 |

### 二值标记特征

| 特征 | 说明 |
|------|------|
| `revenue_missing` | 是否缺少收入数据 |
| `revenue_outlier` | 是否为收入离群值 (3×IQR) |
| `products_missing` | 是否缺少产品描述 |
| `country_missing` | 是否缺少国家信息 |
| `is_offshore` | 是否注册在避税港/方便旗国家 |
| `is_company` | 是否为公司类型 |
| `is_beneficial_owner` | 是否为受益所有人 |
| `is_person` | 是否为个人 |
| `is_multi_role` | 是否承担多种实体角色 |
| `has_revenue` | 是否有收入数据 |

### 独热编码特征

- **country_** — 国家分类编码（保留前 29 高频 + OTHER）
- **primary_type_** — 实体类型编码

> 最终特征矩阵维度：约 50~70 维（取决于独热编码的类别数）

---

## 🚀 使用方法

### 前置条件

```bash
cd D:\final_vis
python preprocessing\main.py
```

### 运行方向二

```bash
cd D:\final_vis\方向二
python feature_engineering.py
```

### 输出文件

| 文件 | 内容 | 用途 |
|------|------|------|
| `output/feature_matrix.csv` | 公司实体特征矩阵 | **直接用于 K-Means / DBSCAN 聚类** |
| `output/feature_descriptions.json` | 特征列详细说明 | 帮助理解每一列的含义 |
| `output/all_nodes_features.csv` | 全实体特征表 | 包含非公司节点供参考 |

---

## 📈 技术栈

- **Python 3.9+**
- **Pandas** — 数据操作与特征工程
- **NumPy** — 数值计算
- **Scikit-Learn** — `StandardScaler` 标准化

---

## 💡 后续分析建议

### 聚类分析

```python
from sklearn.cluster import KMeans, DBSCAN

# K-Means
kmeans = KMeans(n_clusters=8, random_state=42)
labels = kmeans.fit_predict(feature_matrix)

# DBSCAN（对异常点更敏感）
dbscan = DBSCAN(eps=1.5, min_samples=5)
labels = dbscan.fit_predict(feature_matrix)
# label == -1 的点即为离群点（异常候选）
```

### 降维可视化

```python
import umap

reducer = umap.UMAP(n_components=2, random_state=42)
embedding = reducer.fit_transform(feature_matrix)
# embedding 可直接用于散点图可视化
```

---

## 🔗 与其他方向的关系

| 方向 | 关系 |
|------|------|
| 方向一（图拓扑） | 方向一的拓扑特征可水平拼接 (concatenate) 到本特征矩阵中 |
| 方向三（实体消歧） | 方向三是本方向的前提——干净的实体才能产生准确的特征 |
| 方向四（图嵌入） | 方向四的 Node2Vec 嵌入向量可与本方向属性特征拼接形成融合特征 |
