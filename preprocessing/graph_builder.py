"""
Graph construction from resolved CatchNet entities and cleaned links.

Builds:
  1. Full NetworkX graph — 所有实体（组织 + 自然人）+ 边
  2. Connected component decomposition — 将图切分为"商业集团"
  3. Per-component structure classification — 对每个集团做结构分类

什么是"商业集团"（Business Group）？
  在 CatchNet 中，连通的子图（connected component）通常代表一个
  以公司为核心、辐射到受益所有人、联系人、员工等的商业集团。
  这些集团是异常检测的自然分析单元。
"""

import networkx as nx
from collections import Counter
from .config import MIN_COMPONENT_SIZE, OFFSHORE_COUNTRIES


def build_graph(entities, links):
    """Build a NetworkX graph from resolved entities and cleaned links.

    使用 nx.Graph（无向图）而非 DiGraph:
      虽然原始数据标记为 directed=True，但受益所有权关系本质上
      是双向的（控制权可以是双向的）。对于连通分量分析和特征工程，
      无向图更合适。如果有向性很重要，方向一/graph_topology.py
      会另外构建 DiGraph。

    边聚合策略：
      同一对节点之间可能有多条不同类型的边（如同时有 BO 和 Contact 关系）。
      我们将它们聚合为一条带 types 列表和 weight 的边：
        - types: ["Beneficial Owner", "Company Contacts"]
        - weight: len(types)  — 边权重 = 关系类型数量

    Returns
    -------
    G : nx.Graph
        完整的知识图谱（无向版本）
    entity_lookup : dict
        id → entity dict，方便后续按 id 查询节点属性
    """
    # 构建快速查找表
    entity_lookup = {e["id"]: e for e in entities}

    G = nx.Graph()

    # ── 添加节点 ──
    # 使用 **e 将 entity dict 的所有键值对展开为节点属性
    for e in entities:
        G.add_node(e["id"], **e)

    # ── 添加边（聚合多重边） ──
    edge_count = 0
    for lk in links:
        src = lk["source"]
        tgt = lk["target"]

        # 安全检查：两端节点都必须存在于 entity_lookup 中
        if src not in entity_lookup or tgt not in entity_lookup:
            continue

        # 如果边已存在 → 追加关系类型，增加权重
        if G.has_edge(src, tgt):
            existing = G[src][tgt].get("types", [])
            if lk["type"] not in existing:
                existing.append(lk["type"])
            G[src][tgt]["types"] = existing
            G[src][tgt]["weight"] = len(existing)
        else:
            # 新边 → 创建带初始 types 列表
            G.add_edge(src, tgt, types=[lk["type"]], weight=1)
            edge_count += 1

    return G, entity_lookup


def extract_components(G):
    """Extract connected components sorted by size (descending).

    过滤：节点数 < MIN_COMPONENT_SIZE 的微小分量被排除。
         这些通常是孤立的单节点或双节点对，不构成有意义的商业集团。

    排序：按分量大小降序排列，最大的集团排最前（通常是核心分析目标）。

    Returns
    -------
    list of (component_index, subgraph, size, node_list)
    """
    comps = []
    for i, nodes_in_comp in enumerate(nx.connected_components(G)):
        if len(nodes_in_comp) < MIN_COMPONENT_SIZE:
            continue
        # .copy() 创建独立子图，避免修改时影响原图
        subg = G.subgraph(nodes_in_comp).copy()
        comps.append((i, subg, len(nodes_in_comp), sorted(nodes_in_comp)))
    comps.sort(key=lambda x: -x[2])  # 按大小降序
    return comps


def classify_component_structure(subg):
    """Classify the structural pattern of a business group subgraph.

    结构分类启发式（按优先级）：
      atomic   — ≤3 个节点，最小的组织单元
      star     — 中心节点连接了超过半数的节点（典型壳公司结构）
      clique   — 密度 > 0.5，成员之间高度互联（可能是合法紧密集团）
      network  — 密度 > 0.1，中等连接度
      hub_spoke — 最大度 ≥ 10（轮辐结构，IUU 渔业的典型模式）
      chain    — 默认类别，低密度链式结构

    为什么关注结构类型？
      - "star" 和 "hub_spoke" 是 IUU 渔业网络的常见模式：
        一家公司/个人在中心，控制多家海外壳公司
      - "clique" 更多见于合法的紧密商业合作网络
      - 结构类型为异常检测提供了直观的分类维度
    """
    n_nodes = subg.number_of_nodes()
    n_edges = subg.number_of_edges()

    # 最大可能边数（无向完全图）
    max_possible = n_nodes * (n_nodes - 1) / 2 if n_nodes > 1 else 1
    density = n_edges / max_possible if max_possible > 0 else 0

    # 度分布
    degrees = [d for _, d in subg.degree()]
    max_deg = max(degrees) if degrees else 0
    mean_deg = sum(degrees) / len(degrees) if degrees else 0

    # 节点类型分布
    type_counts = Counter(
        subg.nodes[n].get("primary_type", "Unknown") for n in subg.nodes()
    )

    # 边类型分布（所有边的 types 列表展平）
    all_edge_types = []
    for _, _, data in subg.edges(data=True):
        all_edge_types.extend(data.get("types", []))
    edge_type_counts = Counter(all_edge_types)

    # ── 结构分类 ──
    if n_nodes <= 3:
        structure = "atomic"
    elif max_deg >= n_nodes * 0.5:
        # 中心节点连接了超过半数的节点 → 星型
        structure = "star"
    elif density > 0.5:
        # 高密度 → 团型
        structure = "clique"
    elif density > 0.1:
        # 中等密度 → 网络型
        structure = "network"
    elif max_deg >= 10:
        # 有明显 hub 节点 → 轮辐型
        structure = "hub_spoke"
    else:
        # 低密度低度数 → 链型
        structure = "chain"

    # Beneficial Owner 与 Company 的比率
    bo_count = type_counts.get("Beneficial Owner", 0)
    company_count = type_counts.get("Company", 0)
    # BO 比率 > 1 意味着每个公司对应多个受益所有人（可能层叠结构）
    bo_ratio = bo_count / company_count if company_count > 0 else float("inf")

    return {
        "node_count": n_nodes,
        "edge_count": n_edges,
        "density": round(density, 6),
        "max_degree": max_deg,
        "mean_degree": round(mean_deg, 2),
        "type_distribution": dict(type_counts),
        "edge_type_distribution": dict(edge_type_counts),
        "bo_ratio": round(bo_ratio, 2),
        "structure": structure,
    }


def build_component_table(G, components, top_n=None):
    """Build a list of component summaries for export.

    为每个分量计算：
      - 结构分类（调用 classify_component_structure）
      - 前 5 个关键节点（top_nodes）
      - 国家分布和离岸标记

    Parameters
    ----------
    G : nx.Graph — 完整图（用于查询节点属性）
    components : list — extract_components() 的返回值
    top_n : int or None — 只处理前 N 个分量（默认全部）

    Returns
    -------
    list[dict] — 每个分量一行汇总记录
    """
    rows = []
    for idx, subg, size, comp_nodes in components[:top_n]:
        # 基础结构信息
        info = classify_component_structure(subg)
        info["component_id"] = idx
        info["size"] = size
        info["top_nodes"] = comp_nodes[:5]  # 前 5 个节点（供快速浏览）

        # 国家分布
        countries = set()
        for n in comp_nodes:
            c = subg.nodes[n].get("country")
            if c:
                countries.add(c)
        info["country_count"] = len(countries)
        info["countries"] = sorted(countries)
        # 是否涉及离岸/避税港国家
        info["has_offshore"] = bool(set(countries) & OFFSHORE_COUNTRIES)

        rows.append(info)

    return rows
