# 方向三：基于实体消歧与清洗的预处理（侧重脏数据与关联修复）

## 📌 设计意图

知识图谱中常存在由于**拼写错误、缩写差异、标点不一致**导致的实体重复问题。例如：

| 变体 1 | 变体 2 | 是否同一实体？ |
|--------|--------|:---:|
| `Global Seafoods Ltd.` | `Global Seafoods Limited` | ✓ |
| `Smith & Co. LLC` | `Smith and Company` | ✓ |
| `ATLANTIC FISHING CORP.` | `Atlantic Fishing Corporation` | ✓ |
| `Zhang Fish Processing` | `Zhang Fish Products` | ✗ (不同业务) |

如果不清洗这些重复实体，会导致：
- 图结构被**错误断开**（同一公司的不同拼写被当作两个节点）
- 隐藏的深层关联**无法被发现**
- 特征矩阵中**同一实体出现多次**，聚类结果不可靠

本方向与现有 `preprocessing/resolver.py` 的差异在于：
- `resolver.py` 仅合并在**原始数据中名称完全相同**的记录
- 本模块进一步处理**拼写变体 / 缩写差异**（如 `Ltd.` vs `Limited`）

---

## 🧠 核心分析逻辑

```
                     ┌──────────────────────────────────┐
 clean_nodes.json ──▶│ 文本标准化                        │
                     │ · 小写 + 去标点 + 去空格           │
                     │ · 移除公司后缀 (Ltd/Inc/Corp...)  │
                     │ · 移除括号内容                     │
                     └──────────────┬───────────────────┘
                                    │
                                    ▼
                     ┌──────────────────────────────────┐
                     │ 分桶策略                           │
                     │ · 按 (primary_type, country) 分桶  │
                     │ · 避免跨类型/跨国误匹配             │
                     └──────────────┬───────────────────┘
                                    │
                                    ▼
                     ┌──────────────────────────────────┐
                     │ 模糊匹配 (Fuzzy Matching)          │
                     │ · rapidfuzz token_sort_ratio      │
                     │ · 相似度 > 0.85 → 判定为同一实体    │
                     │ · Union-Find 聚类                  │
                     └──────────────┬───────────────────┘
                                    │
                                    ▼
                     ┌──────────────────────────────────┐
                     │ 选择 canonical_id                 │
                     │ · 优先 Company 类型               │
                     │ · 优先名称较长（信息量大）          │
                     │ · 优先有 revenue 数据              │
                     └──────────────┬───────────────────┘
                                    │
                                    ▼
                     ┌──────────────────────────────────┐
                     │ 更新边列表                         │
                     │ · source/target → canonical_id    │
                     │ · 移除自环 (source==target)        │
                     │ · 合并重复边                        │
                     └──────────────┬───────────────────┘
                                    │
                                    ▼
                     ┌──────────────────────────────────┐
                     │ 输出：resolved_nodes.json          │
                     │      resolved_links.json          │
                     │      resolution_report.json       │
                     └──────────────────────────────────┘
```

---

## 🔧 文本标准化细节

### 公司后缀移除

代码内置了 **60+ 种常见公司后缀及其变体**，覆盖多语言：

| 语言 | 后缀示例 |
|------|----------|
| 英语 | Ltd, Limited, Inc, Corp, LLC, PLC, LLP |
| 德语 | GmbH, AG, GmbH & Co KG |
| 法语 | SA, S.A., Société Anonyme |
| 西班牙语 | S.A. de C.V., S de RL, SL |
| 意大利语 | S.p.A., SpA |
| 荷兰语 | BV, NV |
| 瑞典语 | AB (Aktiebolag) |

### 标准化示例

```
输入: "Global Seafoods Ltd."
输出: "global seafoods"

输入: "Smith & Co., L.L.C."
输出: "smith"

输入: "Atlantic Fishing Corporation"
输出: "atlantic fishing"
```

---

## ⚙️ 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `SIMILARITY_THRESHOLD` | 0.85 | 相似度阈值，高于此值判定为同一实体 |
| `SAME_TYPE_ONLY` | True | 仅在同类型实体间做模糊匹配 |
| `SAME_COUNTRY_ONLY` | True | 仅在同一国家内做模糊匹配 |

---

## 🚀 使用方法

### 前置条件

```bash
# 安装依赖
pip install rapidfuzz pandas numpy

# 确保基础预处理已完成
cd D:\final_vis
python preprocessing\main.py
```

### 运行方向三

```bash
cd D:\final_vis\方向三
python entity_resolution.py
```

### 输入

| 文件 | 来源 |
|------|------|
| `clean_nodes.json` | `preprocessing/output/` |
| `clean_links.json` | `preprocessing/output/` |

### 输出文件

| 文件 | 内容 | 用途 |
|------|------|------|
| `output/resolved_nodes.json` | 消歧后的实体列表 | **替代 clean_nodes.json 用于下游** |
| `output/resolved_links.json` | 消歧后的边列表 | **替代 clean_links.json 用于下游** |
| `output/canonical_id_mapping.csv` | 原始ID → 标准ID 映射表 | 追溯合并过程 |
| `output/resolution_report.json` | 消歧统计报告 | 了解合并规模 |
| `output/merge_groups.csv` | 合并组详情 | 人工审核/验证合并质量 |

---

## 📈 技术栈

- **Python 3.9+**
- **rapidfuzz** — 高性能模糊字符串匹配（推荐）
- **difflib** — 标准库回退方案
- **Pandas / NumPy** — 数据处理

---

## 💡 分析建议

1. **先运行方向三**再跑方向一、二、四 — 干净的实体是其他方向的基础
2. **人工审核** `merge_groups.csv` 中 `member_count >= 5` 的合并组，确认无误合并
3. 对比消歧前后的连通分量变化：合并重复节点后，原本断开的图可能被重新连接
4. 如果发现误合并（不同公司被错误合并），可以降低 `SIMILARITY_THRESHOLD` 为 0.90

---

## 🔗 与其他方向的关系

| 方向 | 关系 |
|------|------|
| 方向一（图拓扑） | 方向三的结果是方向一的**优质输入**（无重复节点的图结构） |
| 方向二（特征工程） | 方向三是方向二的**前置条件**（每个实体只出现一次） |
| 方向四（图嵌入） | 方向三清理后的图可获得更准确的 Node2Vec 嵌入 |
