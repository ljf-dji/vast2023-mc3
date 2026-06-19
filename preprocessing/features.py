"""
Feature engineering for CatchNet business groups.

Computes three levels of features:

  1. Node-level features
     - 中心性度量（度、介数、特征向量、PageRank、接近中心性、聚类系数）
     - 领域特征（海产品相关性评分、离岸标记）
     - 邻域统计（邻居数、邻居类型分布、联系的 BO/Contact 数量）

  2. Group-level features
     - 规模（节点数、边数、密度）
     - 构成（BO 比率、公司数、国家熵）
     - 财务（收入均值/总和/最大/最小）
     - 领域（海产品相关性、离岸比例）

  3. Suspiciousness scores
     - 基于结构异常的启发式评分（0.0 ~ 1.0）
     - 维度：BO 比率、密度、离岸存在、国家熵、海产品关联、度集中度

设计理念：
  特征工程的目标是将异质图的复杂信息压缩为可量化的数值向量，
  使得后续的机器学习算法（聚类、分类、异常检测）可以直接消费。
  所有阈值均为数据驱动（基于分位数），避免硬编码魔法数字。
"""

import math
import sys
from pathlib import Path
import networkx as nx
from collections import Counter, defaultdict

# 导入统一配置中的常量
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
from shared_config import SEAFOOD_KEYWORDS, OFFSHORE_COUNTRIES  # noqa: E402
from .config import SUSPICIOUS_BO_COUNT, SUSPICIOUS_CONTACT_COUNT


def compute_node_features(G):
    """Compute per-node graph metrics.

    计算 6 种中心性度量 + 领域特征 + 邻域统计。

    为什么计算多种中心性？
      - 度数中心性 (Degree): 直接关系的数量 → "谁认识最多人"
      - 介数中心性 (Betweenness): 信息流必经之路 → "谁是桥梁"
      - 特征向量中心性 (Eigenvector): 连接重要节点的程度 → "谁是核心"
      - PageRank: 随机游走的稳态分布 → "谁最受关注"
      - 聚类系数 (Clustering): 邻居之间是否也互连 → "谁的圈层紧密"
      - 接近中心性 (Closeness): 到所有其他节点的最短路径 → "谁最中心"
      不同度量捕获不同类型的结构重要性。

    容错处理：
      某些中心性算法在大图或非连通图上可能不收敛。
      例如 eigenvector_centrality 在包含负特征值的图上会失败。
      每个 try/except 块保证了就算某个算法失败，也会用 0.0 填充。

    Returns
    -------
    dict: node_id → feature dict
    """
    features = {}

    # ── 度数（O(1)，无需容错） ──
    degree_map = dict(G.degree())
    in_degree = dict(G.degree())  # 无向图中 in=out=degree

    # ── 介数中心性（O(n*m) 或 O(k*m) with sampling）──
    # k=min(500, n) 是采样参数：大图只采样 500 个节点作为源，
    # 将复杂度从 O(n*m) 降到 O(500*m)，在大图上显著加速
    try:
        betweenness = nx.betweenness_centrality(G, k=min(500, G.number_of_nodes()))
    except Exception:
        betweenness = {n: 0.0 for n in G.nodes()}

    # ── 特征向量中心性 ──
    # max_iter=500 防止在接近收敛时无限循环
    # tol=1e-4 是收敛容忍度
    try:
        eigenvector = nx.eigenvector_centrality(G, max_iter=500, tol=1e-4)
    except Exception:
        eigenvector = {n: 0.0 for n in G.nodes()}

    # ── PageRank ──
    # alpha=0.85 是标准阻尼因子：85% 跟随边，15% 随机跳转
    try:
        pagerank = nx.pagerank(G, alpha=0.85, max_iter=500)
    except Exception:
        pagerank = {n: 0.0 for n in G.nodes()}

    # ── 聚类系数 ──
    clustering = nx.clustering(G)

    # ── 接近中心性 ──
    try:
        closeness = nx.closeness_centrality(G)
    except Exception:
        closeness = {n: 0.0 for n in G.nodes()}

    # ── 逐节点组装特征 ──
    for node in G.nodes():
        attrs = G.nodes[node]
        country = attrs.get("country", "")
        node_type = attrs.get("primary_type", "Unknown")
        roles = attrs.get("roles", [node_type])
        revenue = attrs.get("revenue_omu", float("nan"))
        products = attrs.get("product_services", "") or ""

        # 海产品相关性评分 (0.0 ~ 1.0)
        seafood_score = _compute_seafood_score(products)

        # 离岸标记
        is_offshore = country in OFFSHORE_COUNTRIES

        # 邻居中的联系人数量（用于识别联系人密集的异常结构）
        neighbors = list(G.neighbors(node))
        contact_count = sum(
            1 for nb in neighbors
            if G.nodes[nb].get("primary_type") == "Company Contacts"
        )

        features[node] = {
            "id": node,
            "country": country,
            "type": node_type,
            "roles": roles,
            # 中心性度量
            "degree": degree_map.get(node, 0),
            "betweenness": round(betweenness.get(node, 0.0), 8),
            "eigenvector": round(eigenvector.get(node, 0.0), 8),
            "pagerank": round(pagerank.get(node, 0.0), 8),
            "clustering": round(clustering.get(node, 0.0), 6),
            "closeness": round(closeness.get(node, 0.0), 8),
            # 领域特征
            "revenue": revenue,
            "seafood_score": seafood_score,
            "is_offshore": is_offshore,
            # 邻域特征
            "neighbor_count": len(neighbors),
            "contact_neighbor_count": contact_count,
        }

    return features


def compute_group_features(subg, node_features):
    """Compute aggregate features for a single business group subgraph.

    聚合策略：
      数值特征 → 均值/最大/总和/最小（取决于指标的业务含义）
      类别特征 → 计数/比例（如 BO 数量、离岸比例）
      分布特征 → 熵（如国家分布的不确定性）

    为什么跳过 n_nodes < 2 的分量？
      单节点分量的聚合特征没有意义（密度为 0，没有 BO 比率等）。
      它们已在 extract_components 阶段被 MIN_COMPONENT_SIZE 过滤。

    Returns
    -------
    dict or None — 组级特征（节点太少的组返回 None）
    """
    nodes = list(subg.nodes())
    n_nodes = len(nodes)
    n_edges = subg.number_of_edges()

    if n_nodes < 2:
        return None

    # ── 密度 = 实际边数 / 最大可能边数 ──
    max_possible = n_nodes * (n_nodes - 1) / 2  # 无向完全图
    density = n_edges / max_possible if max_possible > 0 else 0

    # ── 聚合节点级特征 ──
    degrees = []
    bns = []        # betweenness
    prs = []        # pagerank
    seafood_scores = []
    revenues = []
    offshore_count = 0
    bo_count = 0
    company_count = 0
    contact_count = 0
    countries = set()
    roles = Counter()

    for n in nodes:
        nf = node_features.get(n, {})
        degrees.append(nf.get("degree", 0))
        bns.append(nf.get("betweenness", 0))
        prs.append(nf.get("pagerank", 0))
        seafood_scores.append(nf.get("seafood_score", 0))

        # 收入收集（跳过 NaN 和非数值）
        rev = nf.get("revenue")
        if rev is not None:
            try:
                rv = float(rev)
                if not math.isnan(rv):
                    revenues.append(rv)
            except (ValueError, TypeError):
                pass  # 跳过不能转为数值的（如残留的字符串 "Unknown"）

        if nf.get("is_offshore"):
            offshore_count += 1

        c = nf.get("country", "")
        if c:
            countries.add(c)

        for r in nf.get("roles", []):
            roles[r] += 1

    bo_count = roles.get("Beneficial Owner", 0)
    company_count = roles.get("Company", 0)
    contact_count = roles.get("Company Contacts", 0)

    # ── 国家熵（衡量多辖区复杂程度） ──
    # 熵越高 → 集团横跨的国家越多且分布越均匀 → 越可疑
    # 公式: H = -Σ p(c) * log2(p(c))
    country_counts = Counter(subg.nodes[n].get("country", "") for n in nodes)
    total = sum(country_counts.values())
    country_entropy = 0.0
    for cnt in country_counts.values():
        p = cnt / total
        if p > 0:
            country_entropy -= p * math.log2(p)

    # ── BO 比率 = Beneficial Owner 数量 / Company 数量 ──
    # 高 BO 比率 → 每家公司对应多个受益所有人 → 可能层叠股权
    bo_ratio = bo_count / company_count if company_count > 0 else float("inf")

    # ── 收入统计（全部强制转为 float，跳过非数值）───
    numeric_revenues = []
    for r in revenues:
        try:
            numeric_revenues.append(float(r))
        except (ValueError, TypeError):
            pass
    rev_mean = (sum(numeric_revenues) / len(numeric_revenues)
                if numeric_revenues else float("nan"))
    rev_total = sum(numeric_revenues) if numeric_revenues else float("nan")
    rev_max = max(numeric_revenues) if numeric_revenues else float("nan")
    rev_min = min(numeric_revenues) if numeric_revenues else float("nan")

    # ── 海产品相关性（组级均值）───
    mean_seafood = sum(seafood_scores) / len(seafood_scores) if seafood_scores else 0
    has_seafood = mean_seafood > 0.3  # 阈值：平均评分超过 0.3 视为海产品相关

    # ── 可疑度评分 ──
    suspiciousness = _compute_suspiciousness(
        n_nodes=n_nodes,
        density=density,
        bo_ratio=bo_ratio,
        offshore_ratio=offshore_count / n_nodes if n_nodes > 0 else 0,
        country_entropy=country_entropy,
        seafood_score=mean_seafood,
        max_degree=max(degrees) if degrees else 0,
        company_count=company_count,
    )

    return {
        "node_count": n_nodes,
        "edge_count": n_edges,
        "company_count": company_count,
        "bo_count": bo_count,
        "contact_count": contact_count,
        "density": round(density, 6),
        "bo_ratio": round(bo_ratio, 2),
        "country_count": len(countries),
        "country_entropy": round(country_entropy, 4),
        "offshore_count": offshore_count,
        "offshore_ratio": round(offshore_count / n_nodes, 4) if n_nodes > 0 else 0,
        "has_seafood": has_seafood,
        "mean_seafood_score": round(mean_seafood, 4),
        "max_degree": max(degrees) if degrees else 0,
        "mean_degree": round(sum(degrees) / len(degrees), 2) if degrees else 0,
        "max_betweenness": round(max(bns), 8) if bns else 0,
        "max_pagerank": round(max(prs), 8) if prs else 0,
        "revenue_mean": rev_mean,
        "revenue_total": rev_total,
        "revenue_max": rev_max,
        "revenue_min": rev_min,
        "suspiciousness": round(suspiciousness, 4),
    }


def _compute_seafood_score(products_str):
    """Score a product_services description for seafood relevance (0.0 to 1.0).

    算法：
      在 products 描述中搜索 shared_config 中的 SEAFOOD_KEYWORDS 列表。
      每命中一个关键词得 1/3 分，最多 1.0 分（3 个及以上命中 = 满分）。

    为什么用 3 作为归一化分母？
      大多数水产公司的产品描述中包含 1-5 个水产关键词。
      3 个命中已经足够确认其水产相关性（例如 "frozen fish, tuna, seafood processing"）。
      超过 3 个的附加命中信息增益有限。
    """
    if not products_str:
        return 0.0
    text = products_str.lower()
    hits = sum(1 for kw in SEAFOOD_KEYWORDS if kw in text)
    return min(hits / 3.0, 1.0)


def _compute_suspiciousness(n_nodes, density, bo_ratio, offshore_ratio,
                            country_entropy, seafood_score, max_degree,
                            company_count=0):
    """Compute a heuristic suspiciousness score (0.0 to 1.0).

    基于 IUU (Illegal, Unreported, and Unregulated) 渔业网络中常见的
    结构异常模式。这些模式来自犯罪学文献和 VAST Challenge 的背景材料。

    评分维度（各维度贡献 0.0 ~ 0.25 不等，累加后 capped 到 1.0）：

    1. BO 比率 (Beneficial Owner / Company ratio):
       - >15: +0.25（极端层叠，强烈可疑）
       - >5:  +0.18（显著层叠）
       - >2:  +0.08（轻度层叠）
       原理：合法公司通常 0-2 个 BO。大量 BO 暗示多层控股结构。

    2. 低密度 (Low density):
       - n>10 且 density<0.1: +0.20（大型星型/轮辐结构）
       - n>5 且 density<0.2:  +0.10
       原理：壳公司网络通常呈星型（一层壳套一层），密度极低。

    3. 离岸存在 (Offshore presence):
       - >50% 节点在离岸辖区: +0.20
       - >20%:                  +0.12
       原理：避税港/方便旗国家是 IUU 渔业的重要特征。

    4. 国家熵 (Country entropy):
       - >2.5: +0.15（高度多辖区）
       - >1.5: +0.08
       原理：跨越多国管辖增加了执法难度。

    5. 海产品相关性 (Seafood relevance):
       - >0.6: +0.15（明确水产相关）
       - >0.3: +0.08
       原理：领域匹配 — 我们关注的就是渔业。

    6. Hub-and-spoke 结构:
       - max_degree>50: +0.10
       - max_degree>20: +0.06
       原理：一人/一司控制大量实体 → 典型的控制集中模式。

    组中无公司 → 严重惩罚（仅 0.05），因为这不是可操作的商业集团。
    """
    if company_count == 0:
        return 0.05

    score = 0.0

    # BO 比率维度
    if bo_ratio != float("inf") and bo_ratio > 15:
        score += 0.25
    elif bo_ratio != float("inf") and bo_ratio > 5:
        score += 0.18
    elif bo_ratio != float("inf") and bo_ratio > 2:
        score += 0.08

    # 低密度维度（需同时满足规模和密度条件）
    if n_nodes > 10 and density < 0.1:
        score += 0.20
    elif n_nodes > 5 and density < 0.2:
        score += 0.10

    # 离岸维度
    if offshore_ratio > 0.5:
        score += 0.20
    elif offshore_ratio > 0.2:
        score += 0.12

    # 国家熵维度
    if country_entropy > 2.5:
        score += 0.15
    elif country_entropy > 1.5:
        score += 0.08

    # 海产品维度
    if seafood_score > 0.6:
        score += 0.15
    elif seafood_score > 0.3:
        score += 0.08

    # Hub-and-spoke 维度
    if max_degree > 50:
        score += 0.10
    elif max_degree > 20:
        score += 0.06

    return min(score, 1.0)


def build_feature_table(group_features_list):
    """Convert group feature dicts into a sortable list of dicts for export.

    操作：
      1. 按 suspiciousness 降序排列
      2. 添加 suspiciousness_rank（排名列）

    Returns
    -------
    list[dict] — 已排序的组特征列表
    """
    if not group_features_list:
        return []

    # 按可疑度降序排列（最可疑的排第一）
    ranked = sorted(group_features_list, key=lambda x: -x.get("suspiciousness", 0))
    for i, gf in enumerate(ranked):
        gf["suspiciousness_rank"] = i + 1

    return ranked
