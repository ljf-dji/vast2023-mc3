"""
方向四：基于图嵌入表示（Graph Embedding）的预处理（侧重隐式特征挖掘）
======================================================================

设计意图：
  传统的手工拓扑特征（度数、中心性等）可能无法捕获复杂的深层非线性关系。
  通过图嵌入算法将异质图中的节点转化为低维稠密向量，方便在大规模网络中
  快速发现异常。

核心功能：
  1. 异质图转同质图（提取特定关系子图，合并边权重）
  2. 随机游走序列生成（Random Walks）—— 将拓扑关系转化为文本序列
  3. Node2Vec 向量化编码 —— 生成节点的低维稠密向量
  4. 融合嵌入特征 + 属性特征 —— 形成联合特征集
  5. 输出嵌入向量供下游分析（异常检测、降维可视化、聚类）

两种实现方式（自动选择最佳可用方案）：
  A. 基于 node2vec 库（pip install node2vec）—— 推荐，性能更好
  B. 基于 gensim Word2Vec + 自定义随机游走 —— 备选，不依赖 node2vec

Node2Vec 算法简介：
  Node2Vec 将图上的随机游走视为"句子"，将节点视为"词"，
  然后用 Word2Vec (Skip-gram) 训练出每个节点的稠密向量。
  参数 p 和 q 控制游走策略：
    - p (return): 控制返回上一节点的概率。p 小 → 局部探索（BFS）
    - q (in-out): 控制向外探索的概率。q 小 → 深度优先（DFS）
  通过调整 p/q，可以在 BFS（微观视角/结构等价）和 DFS（宏观视角/社区发现）之间权衡。

输入：preprocessing/output/clean_nodes.json + clean_links.json
输出：方向四/output/node_embeddings.csv + fused_features.csv + company_embeddings.csv
"""

import json
import math
import sys
import random
from pathlib import Path
from collections import Counter
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Set

import numpy as np
import pandas as pd
import networkx as nx

# ── Paths (dynamically computed from script location) ───────────────
# __file__ 动态计算路径，脚本可任意位置执行
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT))
from shared_config import (  # noqa: E402 — import 必须在 sys.path 调整之后
    CLEAN_NODES_JSON, CLEAN_LINKS_JSON,
    SEAFOOD_KEYWORDS, OFFSHORE_COUNTRIES,
    EMBEDDING_DIM, NUM_WALKS, WALK_LENGTH,
    NODE2VEC_P, NODE2VEC_Q, W2V_WINDOW, W2V_EPOCHS, W2V_WORKERS,
)
CLEAN_NODES = CLEAN_NODES_JSON
CLEAN_LINKS = CLEAN_LINKS_JSON

# ── Node2Vec 配置（从 shared_config 统一导入，避免各脚本不一致）───
# EMBEDDING_DIM: 嵌入向量维度（64 是经验值，VC 数据集规模下效果足够）
# NUM_WALKS: 每个节点发起的随机游走次数（10 次覆盖大多数局部结构）
# WALK_LENGTH: 每次游走的最大步数（30 步在大图上平衡覆盖与计算）
# NODE2VEC_P: 返回参数（1.0 = 中性，不偏向也不抑制返回）
# NODE2VEC_Q: 探索参数（0.5 < 1.0 = 偏 DFS，沿路径探索更远）
# W2V_WINDOW: Word2Vec 上下文窗口（10 个节点为上下文）
# W2V_EPOCHS: Word2Vec 训练轮数（20 轮稳定收敛）
# W2V_WORKERS: 并行线程数（4 = 多核加速，与主流笔记本 CPU 匹配）

# ── 方案选择 ──────────────────────────────────────────────────────────
# True  = 优先使用 node2vec 库（性能好、参数标准化）
# False = 使用 gensim + 自定义游走（不依赖 node2vec 库安装）
USE_NODE2VEC_LIB = True

# ── 库可用性检测（运行时动态判断，非 import 时）────────────────────────
HAS_NODE2VEC = False
HAS_GENSIM = False

try:
    from node2vec import Node2Vec
    HAS_NODE2VEC = True
except ImportError:
    pass  # node2vec 未安装，后续自动回退到 gensim

try:
    from gensim.models import Word2Vec
    HAS_GENSIM = True
except ImportError:
    pass  # gensim 也未安装 → 运行时报错并提示安装命令


# ══════════════════════════════════════════════════════════════════════
# 1. DATA LOADING & GRAPH CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════

def load_data() -> Tuple[List[Dict], List[Dict]]:
    """加载清洗后的节点和边数据。

    数据来自 preprocessing/main.py 的 EXPORT 阶段。
    节点格式：id, country, primary_type, roles, revenue_omu, product_services
    边格式：  source, target, type

    Returns
    -------
    nodes : list[dict] — 消歧后的实体
    links : list[dict] — 去重后的边
    """
    with open(CLEAN_NODES, "r", encoding="utf-8") as f:
        nodes = json.load(f)
    with open(CLEAN_LINKS, "r", encoding="utf-8") as f:
        links = json.load(f)
    print(f"[加载] 节点: {len(nodes):,}, 边: {len(links):,}")
    return nodes, links


def build_homogeneous_graph(
    nodes: List[Dict],
    links: List[Dict],
) -> nx.Graph:
    """构建简化同质图用于 Node2Vec 游走。

    为什么构建同质图？
      Node2Vec 算法本身不区分节点/边的类型。
      异质图的"异质性"通过节点属性（primary_type）在后续的
      特征拼接（fuse_features）中体现，而不是在图结构层面。

    边权重策略（加权聚合多条不同类型边）:
      - 同一对节点之间可能有多条不同类型的边
        （例如 A 既是 B 的 BO 又是 Contact）
      - 将这些边合并为一条，权重 = 各边权重的累加
      - Beneficial Owner 边权重 × 2（BO 关系比 Contact 更强）
      - Company Contacts 边权重 × 1
      - 权重截断到 max 10.0（防止少数 hub 节点主导游走）

    为什么 BO 边权重加倍？
      BO→Company 是控制/所有权关系，是异常检测的核心信号。
      在随机游走中加倍权重意味着游走更倾向沿 BO 边走，
      从而在嵌入空间中更好地捕获股权控制结构。

    Returns
    -------
    G : nx.Graph — 无向加权同质图
    """
    print("[图构建] 构建加权同质图...")

    G = nx.Graph()

    # ── 添加节点及属性（保留所有字段供后续属性特征提取）──
    node_lookup = {}
    for n in nodes:
        nid = n["id"]
        G.add_node(
            nid,
            primary_type=n.get("primary_type", "Unknown"),
            country=n.get("country", ""),
            revenue_omu=n.get("revenue_omu"),
            product_services=n.get("product_services", ""),
        )
        node_lookup[nid] = n

    # ── 合并边并计算权重 ──
    edge_weights = {}
    for lk in links:
        src = lk["source"]
        tgt = lk["target"]
        if src not in node_lookup or tgt not in node_lookup:
            continue  # 安全检查：两端节点必须存在

        # 键用排序元组（无向图不区分 src/tgt 顺序）
        key = (src, tgt) if src < tgt else (tgt, src)

        # BO 边权重 2.0，其他 1.0
        w = 2.0 if lk["type"] == "Beneficial Owner" else 1.0
        edge_weights[key] = edge_weights.get(key, 0) + w

    # 添加加权边（权重截断到 10，避免极端 hub 主导游走）
    for (u, v), w in edge_weights.items():
        G.add_edge(u, v, weight=min(w, 10.0))

    print(f"  图节点: {G.number_of_nodes():,}, 边: {G.number_of_edges():,}")
    return G


# ══════════════════════════════════════════════════════════════════════
# 2. NODE2VEC EMBEDDING (方案A: node2vec 库)
# ══════════════════════════════════════════════════════════════════════

def node2vec_with_lib(G: nx.Graph) -> Tuple[np.ndarray, List[str], Dict]:
    """使用 node2vec 库生成节点嵌入。

    方案 A 的工作流程：
      1. Node2Vec 对象在图上生成随机游走序列（内部用 alias sampling）
      2. 调用 .fit() 用 Skip-gram Word2Vec 训练节点向量
      3. 提取所有节点的嵌入向量为 numpy 数组

    优点：
      - Alias sampling 使得转移概率的计算是 O(1)
      - 内部优化过，比手写游走快数倍
      - 参数标准化，与论文完全一致

    Returns
    -------
    embeddings : np.ndarray — shape=(n_nodes, embed_dim)，每行一个节点的嵌入向量
    node_ids : list[str] — 与 embeddings 行顺序对应的节点 ID 列表
    info : dict — 嵌入方法/参数的元信息
    """
    print(f"\n[Node2Vec · 库方案]")
    print(f"  dim={EMBEDDING_DIM}, walks={NUM_WALKS}, "
          f"length={WALK_LENGTH}, p={NODE2VEC_P}, q={NODE2VEC_Q}")

    # ── 创建 Node2Vec 模型 ──
    # quiet=True 抑制 node2vec 库内部的进度条输出（与我们的进度系统冲突）
    n2v = Node2Vec(
        G,
        dimensions=EMBEDDING_DIM,    # 嵌入维度（64 维在 VC 数据上平衡效果与速度）
        walk_length=WALK_LENGTH,     # 每次游走的步数
        num_walks=NUM_WALKS,         # 每个节点发起的游走次数
        p=NODE2VEC_P,               # 返回参数（1.0 = 中性）
        q=NODE2VEC_Q,               # 探索参数（0.5 = 偏 DFS 向外探索）
        workers=W2V_WORKERS,         # 并行游走线程数
        quiet=True,
    )

    # ── 训练 Word2Vec ──
    # sg=1 = Skip-gram（对 Node2Vec 效果优于 CBOW）
    #   原因：Skip-gram 用中心词预测上下文，在小数据上比 CBOW 更鲁棒
    # min_count=1：不丢弃任何节点（哪怕只有一个游走序列经过它）
    print("  训练 Word2Vec...")
    model = n2v.fit(
        window=W2V_WINDOW,           # 上下文窗口大小
        min_count=1,
        sg=1,                        # Skip-gram
        epochs=W2V_EPOCHS,           # 训练轮数
    )

    # ── 提取嵌入向量 ──
    # model.wv[n] 返回节点 n 的 (dim,) 维 numpy 向量
    node_ids = list(G.nodes())
    embeddings = np.array([model.wv[n] for n in node_ids])

    print(f"  嵌入矩阵: {embeddings.shape}")

    info = {
        "method": "node2vec_lib",
        "dim": EMBEDDING_DIM,
        "num_walks": NUM_WALKS,
        "walk_length": WALK_LENGTH,
        "p": NODE2VEC_P,
        "q": NODE2VEC_Q,
        "window": W2V_WINDOW,
        "epochs": W2V_EPOCHS,
    }

    return embeddings, node_ids, info


# ══════════════════════════════════════════════════════════════════════
# 3. NODE2VEC EMBEDDING (方案B: 自定义随机游走 + gensim Word2Vec)
# ══════════════════════════════════════════════════════════════════════

def _biased_random_walk(G, start_node, walk_length, p, q):
    """执行一次有偏随机游走（Node2Vec 风格的 2nd-order 随机游走）。

    与简单随机游走的区别：
      简单随机游走：每一步从邻居中均匀随机选择（1st-order Markov）
      Node2Vec 游走：每一步取决于"上一节点"和"当前节点"的关系
        (2nd-order Markov)，通过 p 和 q 控制方向偏好。

    转移概率（从当前节点 cur，考虑上一个节点 prev）：
      对于每个邻居 nb：
        - 如果 nb == prev（原路返回）→ 权重 = 1/p
        - 如果 nb 与 prev 有边（距离 prev 为 1）→ 权重 = 1
        - 如果 nb 与 prev 无边（距离 prev 为 2）→ 权重 = 1/q

    参数解读：
      p (return) 大 → 抑制返回 → 广度优先探索（BFS-like）
      p (return) 小 → 鼓励返回 → 局部挖掘
      q (in-out) 大 → 抑制外探 → 局部社区内游走（BFS-like）
      q (in-out) 小 → 鼓励外探 → 向远方探索（DFS-like）

    在 IUU 渔业分析中：
      我们用 q=0.5（偏 DFS）来沿股权链条向远处探索。
      这对发现深层多跳受益所有权关系很重要。
    """
    walk = [start_node]

    while len(walk) < walk_length:
        cur = walk[-1]
        neighbors = list(G.neighbors(cur))
        if not neighbors:
            # 死胡同 — 当前节点没有邻居，游走提前终止
            break

        if len(walk) == 1:
            # 第一步没有"上一节点"，均匀随机选择
            walk.append(random.choice(neighbors))
        else:
            prev = walk[-2]  # 两个节点前的位置

            # 计算每个邻居的转移权重（2nd-order bias）
            weights = []
            for nb in neighbors:
                if nb == prev:
                    # 原路返回：权重 1/p
                    weights.append(1.0 / p)
                elif G.has_edge(nb, prev):
                    # nb 与 prev 直接相连（距离 1）：权重 1
                    weights.append(1.0)
                else:
                    # nb 与 prev 不相连（距离 2）：权重 1/q
                    weights.append(1.0 / q)

            # 归一化为概率分布
            total = sum(weights)
            probs = [w / total for w in weights]
            # 加权随机选择下一步
            walk.append(random.choices(neighbors, weights=probs, k=1)[0])

    return walk


def node2vec_with_gensim(G: nx.Graph) -> Tuple[np.ndarray, List[str], Dict]:
    """使用自定义 Node2Vec 随机游走 + gensim Word2Vec 生成嵌入。

    方案 B 的工作流程：
      1. 为每个节点生成 NUM_WALKS 次有偏随机游走
      2. 将所有游走路径作为"句子"收集起来
      3. 用 gensim Word2Vec (Skip-gram) 训练节点向量

    与方案 A 的差异：
      - 自定义游走（手写 _biased_random_walk）vs node2vec 库的 alias sampling
      - gensim Word2Vec vs node2vec 库内封装的 Word2Vec
      - 效果等价但速度较慢（Python 实现 vs C/Cython 优化）

    为什么保留方案 B？
      node2vec 库在部分 Windows 环境中因 C++ 编译依赖而安装失败。
      方案 B 作为纯 Python 回退，只需要 pip install gensim。

    Returns
    -------
    embeddings : np.ndarray — shape=(n_nodes, embed_dim)
    node_ids : list[str] — 节点 ID 列表（保留原始字符串格式）
    info : dict — 嵌入方法/参数的元信息
    """
    print(f"\n[Node2Vec · Gensim 方案]")
    print(f"  dim={EMBEDDING_DIM}, walks={NUM_WALKS}, "
          f"length={WALK_LENGTH}, p={NODE2VEC_P}, q={NODE2VEC_Q}")

    nodes = list(G.nodes())
    all_walks = []

    # ── 为每个节点生成随机游走 ──
    # 复杂度：O(N * NUM_WALKS * WALK_LENGTH)，大图上可能较慢
    for i, node in enumerate(nodes):
        if i % 5000 == 0 and i > 0:
            # 每 5000 个节点打印进度（数万节点级别的图可能需要几分钟）
            print(f"  游走进度: {i}/{len(nodes)}")
        for _ in range(NUM_WALKS):
            walk = _biased_random_walk(G, node, WALK_LENGTH, NODE2VEC_P, NODE2VEC_Q)
            if len(walk) >= 2:  # 至少 2 个节点才有共现关系
                # 转为字符串列表（gensim 要求 "sentences" 是 list of str list）
                all_walks.append([str(n) for n in walk])

    print(f"  游走序列: {len(all_walks):,}")

    # ── 训练 Skip-gram Word2Vec ──
    print("  训练 Skip-gram Word2Vec...")
    model = Word2Vec(
        all_walks,
        vector_size=EMBEDDING_DIM,    # 嵌入维度
        window=W2V_WINDOW,            # 上下文窗口
        min_count=1,                  # 不丢弃低频节点
        sg=1,                         # Skip-gram（优于 CBOW 对小图）
        workers=W2V_WORKERS,          # 并行线程数
        epochs=W2V_EPOCHS,            # 训练轮数
    )

    # ── 提取嵌入向量 ──
    # 确保输出顺序与 G.nodes() 一致
    node_ids_ordered = [str(n) for n in nodes]
    embeddings = np.array([model.wv[n] for n in node_ids_ordered])

    print(f"  嵌入矩阵: {embeddings.shape}")

    info = {
        "method": "node2vec_gensim_custom",
        "dim": EMBEDDING_DIM,
        "num_walks": NUM_WALKS,
        "walk_length": WALK_LENGTH,
        "p": NODE2VEC_P,
        "q": NODE2VEC_Q,
        "window": W2V_WINDOW,
        "epochs": W2V_EPOCHS,
        "total_walks": len(all_walks),
    }

    return embeddings, node_ids_ordered, info


# ══════════════════════════════════════════════════════════════════════
# 4. ATTRIBUTE FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════

def extract_attribute_features(
    nodes: List[Dict],
    node_ids: List[str],
) -> np.ndarray:
    """为每个节点提取基本的属性数值特征。

    将属性特征与图结构嵌入进行水平拼接，形成融合特征。

    提取的特征（与嵌入向量互补）：
    - revenue_omu（数值，NaN → 填充 0）：公司规模/经济能力
    - is_offshore（二值）：是否在避税港/方便旗管辖区注册
    - seafood_hits（连续）：产品描述中水产关键词命中数（未归一化）

    为什么只用 3 个属性特征？
      "少即是多"原则。如果属性特征太多，拼接后可能淹没
      图结构嵌入的信息（维度不匹配：3 vs 64）。
      更丰富的属性特征在方向二/feature_engineering.py 中构建。
      这里只提供最核心的商业属性信号。

    Returns
    -------
    attr_matrix : np.ndarray — shape=(n_nodes, 3)，列顺序为
                  [revenue, is_offshore, seafood_hits]
    """
    node_lookup = {n["id"]: n for n in nodes}

    # 计算海产品关键词命中数（使用 shared_config 中 40+ 个关键词）
    def calc_seafood_hits(ps):
        if not ps or not isinstance(ps, str):
            return 0
        text = ps.lower()
        return sum(1 for kw in SEAFOOD_KEYWORDS if kw in text)

    rows = []
    for nid in node_ids:
        node = node_lookup.get(nid, {})

        # ── Revenue ──
        # NaN → 0：嵌入空间中，缺失收入的公司被推到一个"无信息"位置
        rev = node.get("revenue_omu")
        if rev is None or (isinstance(rev, float) and math.isnan(rev)):
            rev = 0.0
        else:
            rev = float(rev)

        # ── Offshore ──
        country = node.get("country", "") or ""
        is_offshore = 1.0 if country in OFFSHORE_COUNTRIES else 0.0

        # ── Seafood hits ──
        ps = node.get("product_services", "")
        seafood_hits = float(calc_seafood_hits(ps))

        rows.append([rev, is_offshore, seafood_hits])

    attr_matrix = np.array(rows, dtype=np.float64)
    print(f"[属性特征] 维度: {attr_matrix.shape} "
          f"(revenue, is_offshore, seafood_hits)")

    return attr_matrix


# ══════════════════════════════════════════════════════════════════════
# 5. FUSION: STRUCTURE + ATTRIBUTE
# ══════════════════════════════════════════════════════════════════════

def fuse_features(
    embeddings: np.ndarray,
    attr_matrix: np.ndarray,
) -> np.ndarray:
    """将图结构嵌入（Node2Vec）与节点属性特征水平拼接。

    拼接前对属性特征做标准化（Z-score 归一化）。

    为什么需要标准化？
      Node2Vec 嵌入向量的每个维度大约在 [-1, 1] 范围（由 Word2Vec 训练决定）。
      但属性特征中 revenue 可能达到百万级。
      如果不做标准化，revenue 列的方差会完全主导融合特征，
      使图结构信息在距离计算中失效。

    标准化方法：Z-score = (x - mean) / (std + eps)
      - mean=0, std≈1：与结构嵌入量级一致
      - eps=1e-8：防止 std=0 时的除零错误
      - 标准化后 NaN（std=0 的列）→ 填充为 0

    Returns
    -------
    fused : np.ndarray — shape=(n_nodes, embed_dim + 3)
    """
    # Z-score 标准化
    attr_norm = (attr_matrix - attr_matrix.mean(axis=0)) / (
        attr_matrix.std(axis=0) + 1e-8
    )
    # 如果某列 std=0（所有值相同），归一化产生 NaN → 填充 0
    attr_norm = np.nan_to_num(attr_norm, nan=0.0)

    # 水平拼接（沿 columns 方向）
    fused = np.hstack([embeddings, attr_norm])
    print(f"[融合特征] 结构嵌入 ({embeddings.shape[1]}维) "
          f"+ 属性特征 ({attr_norm.shape[1]}维) "
          f"= 融合特征 ({fused.shape[1]}维)")

    return fused


# ══════════════════════════════════════════════════════════════════════
# 6. EXPORT
# ══════════════════════════════════════════════════════════════════════

def export_results(
    embeddings: np.ndarray,
    fused: np.ndarray,
    node_ids: List[str],
    nodes: List[Dict],
    embeddings_info: Dict,
):
    """导出所有嵌入和融合特征。

    4 个输出文件：
      1. node_embeddings.csv
         → 所有节点的 64 维纯结构嵌入 + type/country 标签
         → 可用于: t-SNE/UMAP 降维、图距离计算

      2. fused_features.csv
         → 67 维融合嵌入（64 维结构 + 3 维属性）
         → 可用于: 异常检测、K-Means 聚类

      3. company_embeddings.csv
         → 仅公司实体的纯结构嵌入
         → 可用于: 公司相似度分析、公司聚类

      4. embedding_info.json
         → 嵌入方法的元信息（参数、统计）
         → 方便后续复现和文档化
    """
    print("\n" + "=" * 60)
    print("  导出结果")
    print("=" * 60)

    node_lookup = {n["id"]: n for n in nodes}

    # 1) 纯结构嵌入 (Node2Vec 的 64 维向量)
    path = OUTPUT_DIR / "node_embeddings.csv"
    # 列名: emb_0, emb_1, ..., emb_63
    emb_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
    emb_df = pd.DataFrame(embeddings, columns=emb_cols, index=node_ids)
    emb_df.index.name = "node_id"

    # 附加 type 和 country 标签（方便在 CSV 中按类型/国家筛选）
    emb_df["primary_type"] = [
        node_lookup.get(nid, {}).get("primary_type", "") for nid in node_ids
    ]
    emb_df["country"] = [
        node_lookup.get(nid, {}).get("country", "") for nid in node_ids
    ]
    emb_df.to_csv(path, encoding="utf-8-sig")
    print(f"  ✓ node_embeddings.csv ({embeddings.shape[0]:,} 行 × "
          f"{embeddings.shape[1]} 维)")

    # 2) 融合特征 (结构 + 属性 = 67 维)
    path = OUTPUT_DIR / "fused_features.csv"
    fused_cols = [f"fused_{i}" for i in range(fused.shape[1])]
    fused_df = pd.DataFrame(fused, columns=fused_cols, index=node_ids)
    fused_df.index.name = "node_id"
    fused_df["primary_type"] = emb_df["primary_type"]
    fused_df["country"] = emb_df["country"]
    fused_df.to_csv(path, encoding="utf-8-sig")
    print(f"  ✓ fused_features.csv ({fused.shape[0]:,} 行 × "
          f"{fused.shape[1]} 维)")

    # 3) 仅公司实体的嵌入（方便下游只关注公司层面）
    company_ids = [
        nid for nid in node_ids
        if node_lookup.get(nid, {}).get("primary_type") == "Company"
    ]
    if company_ids:
        path = OUTPUT_DIR / "company_embeddings.csv"
        # 找到公司节点在 node_ids 中的索引，用索引切片嵌入数组
        company_indices = [node_ids.index(cid) for cid in company_ids]
        company_emb = embeddings[company_indices]
        company_df = pd.DataFrame(
            company_emb,
            columns=[f"emb_{i}" for i in range(company_emb.shape[1])],
            index=company_ids,
        )
        company_df.index.name = "node_id"
        company_df.to_csv(path, encoding="utf-8-sig")
        print(f"  ✓ company_embeddings.csv ({len(company_ids):,} 家公司)")

    # 4) 嵌入元信息
    path = OUTPUT_DIR / "embedding_info.json"
    info = {
        "generated_at": datetime.now().isoformat(),
        "embedding_method": embeddings_info.get("method", "unknown"),
        "config": embeddings_info,
        "statistics": {
            "total_nodes": embeddings.shape[0],
            "embedding_dim": embeddings.shape[1],
            "fused_dim": fused.shape[1],
            "company_count": sum(
                1 for nid in node_ids
                if node_lookup.get(nid, {}).get("primary_type") == "Company"
            ),
        },
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f"  ✓ embedding_info.json")

    print(f"\n  所有输出文件保存在: {OUTPUT_DIR}")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  方向四：图嵌入表示（Graph Embedding）")
    print("  VAST 2023 MC3 — 隐式特征挖掘")
    print("=" * 70)

    # ── 库可用性检查与自动策略选择 ──
    print(f"\n[环境检查]")
    print(f"  node2vec 库: {'✓ 可用' if HAS_NODE2VEC else '✗ 未安装'}")
    print(f"  gensim 库:   {'✓ 可用' if HAS_GENSIM else '✗ 未安装'}")

    # 所有库都不可用 → 报错退出，给出安装指引
    if not USE_NODE2VEC_LIB and not HAS_GENSIM:
        print("\n[错误] 需要至少安装一个库：")
        print("  方案A: pip install node2vec")
        print("  方案B: pip install gensim")
        sys.exit(1)

    # 首选不可用但有 gensim → 自动回退
    if USE_NODE2VEC_LIB and not HAS_NODE2VEC and HAS_GENSIM:
        print("  → node2vec 不可用，自动回退到 gensim 方案")

    # 1. 加载数据并构建加权同质图
    nodes, links = load_data()
    G = build_homogeneous_graph(nodes, links)

    # 2. 生成节点嵌入（自动选择方案 A 或 B）
    use_lib = USE_NODE2VEC_LIB and HAS_NODE2VEC
    if use_lib:
        embeddings, node_ids, emb_info = node2vec_with_lib(G)
    elif HAS_GENSIM:
        embeddings, node_ids, emb_info = node2vec_with_gensim(G)
    else:
        raise RuntimeError("无可用的嵌入库（node2vec 和 gensim 均未安装）")

    # 3. 提取属性特征（3 维：revenue, offshore, seafood）
    attr_matrix = extract_attribute_features(nodes, node_ids)

    # 4. 融合：结构嵌入 (64 维) + 属性特征 (3 维) = 67 维
    fused = fuse_features(embeddings, attr_matrix)

    # 5. 导出
    export_results(embeddings, fused, node_ids, nodes, emb_info)

    print("\n" + "=" * 70)
    print("  方向四处理完成！")
    print(f"  输出目录: {OUTPUT_DIR}")
    print(f"  嵌入维度: {embeddings.shape[1]}")
    print(f"  融合维度: {fused.shape[1]}")
    print(f"  可用于: t-SNE/UMAP 降维可视化、异常检测、聚类分析")
    print(f"  节点总数: {embeddings.shape[0]:,}")
    print("=" * 70)

    return embeddings, fused, node_ids


if __name__ == "__main__":
    main()
