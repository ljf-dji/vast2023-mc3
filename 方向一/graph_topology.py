"""
方向一：基于图拓扑结构与连通性的预处理（侧重结构异常挖掘）
================================================================

设计意图：
  将知识图谱的拓扑特征显式化，以便于发现拥有孤立、过度复杂、
  多层循环或断开的非正常股权/管理关系的异常企业。

核心功能：
  1. 构建有向图（所有权 + 持股关系）
  2. 计算节点图度量指标（入度、出度、中心性等）
  3. 提取弱连通/强连通分量，标记孤立子图
  4. 提取企业 Ego-Network，计算邻域多样性
  5. 检测循环持股（A→B→C→A）与多层嵌套持股结构
  6. 输出拓扑特征表供异常检测使用

输入：preprocessing/output/clean_nodes.json + clean_links.json
输出：方向一/output/topology_features.csv + cycle_report.json + ego_network_stats.csv

与 preprocessing/features.py 的区别：
  - features.py 在无向图上计算特征（重心是可疑度评分）
  - 本模块在有向图上计算特征（重心是方向性结构：入度控制/出度控制/环路）
  - 本模块还额外做了 Ego-Network 分析和结构异常标记
"""

import json
import math
import sys
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

import networkx as nx
import pandas as pd

# ── Paths (dynamically computed from script location) ───────────────
# 使用 __file__ 动态计算路径，保证脚本可以任意位置执行
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 输入：依赖 preprocessing 流水线的输出
CLEAN_NODES = PROJECT_ROOT / "preprocessing" / "output" / "clean_nodes.json"
CLEAN_LINKS = PROJECT_ROOT / "preprocessing" / "output" / "clean_links.json"

# ── 有向边的类型 ─────────────────────────────────────────────────────
# 只保留有明确方向性的关系类型用于有向图构建：
#   Beneficial Owner → 受益所有人对公司有控制权（方向性明确）
#   Company Contacts  → 联系人代表公司（方向性较弱但仍保留）
# 排除了：同类型公司间的交易、员工关系等（在图构建时不区分方向）
OWNERSHIP_EDGE_TYPES = {"Beneficial Owner", "Company Contacts"}


# ══════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ══════════════════════════════════════════════════════════════════════

def load_data():
    """Load cleaned nodes and links from the preprocessing pipeline output.

    输入文件由 preprocessing/main.py 的 Stage 7 (EXPORT) 生成。
    如果文件不存在，说明预处理流水线尚未运行。

    Returns
    -------
    nodes : list[dict] — 消歧后的实体列表
    links : list[dict] — 去重后的边列表
    """
    with open(CLEAN_NODES, "r", encoding="utf-8") as f:
        nodes = json.load(f)
    with open(CLEAN_LINKS, "r", encoding="utf-8") as f:
        links = json.load(f)
    print(f"[加载] 节点: {len(nodes):,}, 边: {len(links):,}")
    return nodes, links


# ══════════════════════════════════════════════════════════════════════
# 2. DIRECTED GRAPH CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════

def build_directed_graph(nodes, links):
    """构建有向图：只保留所有权/控制权关系边。

    为什么用有向图？
      受益所有权关系是有方向的 — BO → Company 表示控制权流向。
      有向图能揭示：
        - 谁控制谁（入度 vs 出度不对称性）
        - 循环控制结构（强连通分量）
        - 层级深度（上游 → 下游的链长）

    边方向约定：
      source (控制方/受益所有人) → target (被控制公司)
      入度 = 被多少人/实体控制（壳公司特征）
      出度 = 控制了多少实体（核心控股特征）

    Returns
    -------
    G : nx.DiGraph — 有向图，节点为公司、受益所有人、联系人等实体
    """
    G = nx.DiGraph()

    # 添加节点及属性（继承 clean_nodes 的所有字段）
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

    # 添加有向边（仅保留所有权/控制权关系）
    edge_count = 0
    for lk in links:
        etype = lk["type"]
        if etype not in OWNERSHIP_EDGE_TYPES:
            continue  # 跳过非方向性关系（如员工关系、交易关系）
        src = lk["source"]
        tgt = lk["target"]
        if src not in node_lookup or tgt not in node_lookup:
            continue  # 安全检查

        # 边的方向：source → target
        # Beneficial Owner → Company 表示"受益所有人控制公司"
        G.add_edge(src, tgt, type=etype)
        edge_count += 1

    print(f"[有向图] 节点: {G.number_of_nodes():,}, 边: {G.number_of_edges():,}")
    return G


# ══════════════════════════════════════════════════════════════════════
# 3. CONNECTED COMPONENTS
# ══════════════════════════════════════════════════════════════════════

def compute_connected_components(G):
    """计算弱连通分量和强连通分量，标记孤立节点。

    两种连通性概念：
      - 弱连通分量 (WCC)：忽略边方向后的连通性。
        定义的是"商业集团"——通过任意关系连接在一起的实体群。
        每个 WCC 是异常检测的天然分析单元。

      - 强连通分量 (SCC)：考虑边方向后的连通性。
        SCC 大小 > 1 意味着存在环路（A→B→C→A）。
        在 IUU 渔业语境中，强连通分量 = 循环持股结构。

    Returns
    -------
    wcc_map : dict — node → (component_id, component_size)
    scc_map : dict — node → (component_id, component_size)
    component_stats : list[dict] — 每个弱连通分量的统计信息
    """
    # ── 弱连通分量 ──
    wcc_map = {}
    wcc_sizes = {}
    for comp_id, nodes_in_comp in enumerate(nx.weakly_connected_components(G)):
        size = len(nodes_in_comp)
        for node in nodes_in_comp:
            wcc_map[node] = (comp_id, size)
        wcc_sizes[comp_id] = size

    # ── 强连通分量 ──
    scc_map = {}
    for comp_id, nodes_in_comp in enumerate(nx.strongly_connected_components(G)):
        size = len(nodes_in_comp)
        for node in nodes_in_comp:
            scc_map[node] = (comp_id, size)

    # ── 分量统计 ──
    component_stats = []
    for comp_id, nodes_in_comp in enumerate(nx.weakly_connected_components(G)):
        subg = G.subgraph(nodes_in_comp)
        n_nodes = len(nodes_in_comp)
        n_edges = subg.number_of_edges()

        # 类型分布（Company / BO / Person / Contact / Unknown）
        types = Counter(G.nodes[n].get("primary_type", "?") for n in nodes_in_comp)
        # 涉及的国家
        countries = {G.nodes[n].get("country", "") for n in nodes_in_comp}

        component_stats.append({
            "wcc_id": comp_id,
            "node_count": n_nodes,
            "edge_count": n_edges,
            # 有向图密度 = 实际边数 / (n*(n-1))
            "density": round(n_edges / (n_nodes * (n_nodes - 1)), 6) if n_nodes > 1 else 0,
            "company_count": types.get("Company", 0),
            "person_count": types.get("Person", 0),
            "bo_count": types.get("Beneficial Owner", 0),
            "country_count": len(countries),
            "is_isolate": n_nodes == 1,  # 孤立节点（无任何关系连接）
        })

    print(f"[连通分量] WCC: {len(wcc_sizes)}, SCC: {len(scc_map)}, "
          f"孤立节点: {sum(1 for c in component_stats if c['is_isolate']):,}")

    return wcc_map, scc_map, component_stats


# ══════════════════════════════════════════════════════════════════════
# 4. NODE-LEVEL TOPOLOGICAL FEATURES
# ══════════════════════════════════════════════════════════════════════

def compute_node_topology_features(G, wcc_map, scc_map):
    """计算每个公司节点的图拓扑特征。

    特征分为四组：
      A. 度数特征 — 入度（被控制数）、出度（控制数）、总度数
      B. 中心性特征 — 介数、特征向量、PageRank、接近中心性、聚类系数
      C. 连通分量特征 — 所属 WCC/SCC 的 ID 和大小、是否参与环路
      D. 邻域特征 — 邻居数量、邻居类型熵（多样性）

    性能优化：
      - 介数中心性使用采样 (k=min(500, n)) 降低复杂度
      - 特征向量中心性优先使用 numpy 版本（更快）
      - 聚类系数和接近中心性计算在无向等效图上

    Returns
    -------
    pd.DataFrame — 每行为一个节点，列为各拓扑特征
    """
    n_nodes = G.number_of_nodes()
    print(f"[节点特征] 计算 {n_nodes:,} 个节点的拓扑特征...")

    # ── A. 度数（O(1) 查询，无需容错）───────────────────────────────
    out_degree = dict(G.out_degree())
    in_degree = dict(G.in_degree())
    degree = dict(G.degree())

    # ── B. 介数中心性（采样加速）───────────────────────────────────
    # k 是采样节点数，将复杂度从 O(n*m) 降到 O(k*m)
    k_sample = min(500, n_nodes)
    print(f"  计算介数中心性 (采样 k={k_sample})...")
    try:
        betweenness = nx.betweenness_centrality(G, k=k_sample, normalized=True)
    except Exception:
        betweenness = {n: 0.0 for n in G.nodes()}

    # ── C. 特征向量中心性 ──────────────────────────────────────────
    # eigenvector_centrality_numpy 使用幂迭代法的 numpy 实现，比纯 Python 快
    print("  计算特征向量中心性...")
    try:
        eigenvector = nx.eigenvector_centrality_numpy(G)
    except Exception:
        # numpy 版本失败 → 回退到默认实现
        try:
            eigenvector = nx.eigenvector_centrality(G, max_iter=1000, tol=1e-4)
        except Exception:
            eigenvector = {n: 0.0 for n in G.nodes()}

    # ── D. PageRank ──────────────────────────────────────────────────
    # alpha=0.85: 85% 概率跟随边，15% 概率随机跳转到任意节点
    print("  计算 PageRank...")
    try:
        pagerank = nx.pagerank(G, alpha=0.85, max_iter=200)
    except Exception:
        pagerank = {n: 0.0 for n in G.nodes()}

    # ── E. 聚类系数 ──────────────────────────────────────────────────
    # 使用 to_undirected() 因为 DiGraph 的聚类系数定义不同
    print("  计算聚类系数...")
    clustering = nx.clustering(G.to_undirected())

    # ── F. 接近中心性 ───────────────────────────────────────────────
    print("  计算接近中心性...")
    try:
        closeness = nx.closeness_centrality(G)
    except Exception:
        closeness = {n: 0.0 for n in G.nodes()}

    # ── 组装特征表 ──────────────────────────────────────────────────
    rows = []
    for node in G.nodes():
        attrs = G.nodes[node]
        ntype = attrs.get("primary_type", "Unknown")

        # 邻域类型多样性（信息熵）
        # 后继者 = 被本节点指出的节点（out-neighbors）
        # 前驱者 = 指向本节点的节点（in-neighbors）
        # 合起来 = 所有直接关联的邻居
        neighbor_types = Counter(
            G.nodes[nb].get("primary_type", "?")
            for nb in set(G.successors(node)) | set(G.predecessors(node))
        )
        total_nb = sum(neighbor_types.values())
        neighbor_entropy = 0.0  # 熵 = 0 表示所有邻居同类型（最低多样性）
        if total_nb > 0:
            for cnt in neighbor_types.values():
                p = cnt / total_nb
                neighbor_entropy -= p * math.log2(p)

        # SCC 大小 > 1 表示节点在环路中
        scc_id, scc_size = scc_map.get(node, (-1, 1))

        rows.append({
            "node_id": node,
            "node_type": ntype,
            "country": attrs.get("country", ""),
            # A. 度数特征
            "degree": degree.get(node, 0),
            "in_degree": in_degree.get(node, 0),    # 被控制数
            "out_degree": out_degree.get(node, 0),  # 控制数
            # B. 中心性特征（保留 8-10 位小数避免信息损失）
            "betweenness": round(betweenness.get(node, 0.0), 10),
            "eigenvector": round(eigenvector.get(node, 0.0), 10),
            "pagerank": round(pagerank.get(node, 0.0), 10),
            "closeness": round(closeness.get(node, 0.0), 10),
            "clustering_coef": round(clustering.get(node, 0.0), 8),
            # C. 连通分量特征
            "wcc_id": wcc_map.get(node, (-1, 0))[0],
            "wcc_size": wcc_map.get(node, (-1, 0))[1],
            "scc_id": scc_id,
            "scc_size": scc_size,
            "in_cycle": scc_size > 1,  # 强连通分量>1 = 参与循环持股
            # D. 邻域特征
            "neighbor_count": total_nb,
            "neighbor_type_entropy": round(neighbor_entropy, 4),
        })

    df = pd.DataFrame(rows)
    print(f"[节点特征] 完成，共 {len(df)} 行, {len(df.columns)} 列")
    return df


# ══════════════════════════════════════════════════════════════════════
# 5. CYCLE DETECTION (循环持股检测)
# ══════════════════════════════════════════════════════════════════════

def detect_cycles(G, max_cycle_length=8):
    """检测有向图中的环路（循环持股结构）。

    使用两类方法互补：

    a) 强连通分量（SCC）— 速度快，找所有环
       大小 > 1 的 SCC 必然包含环路（这是 SCC 的数学性质）。
       但 SCC 不告诉你具体环有哪些。

    b) 简单环枚举 — 针对每个含环 SCC 枚举具体环路
       使用 nx.simple_cycles 在每个含环 SCC 子图中枚举。
       限制 max_cycle_length 避免长环枚举的组合爆炸。
       跳过 >100 节点的 SCC（枚举复杂度太高）。

    参数
    ----
    max_cycle_length : int
        枚举环的最大长度。默认 8 — 超过 8 层的循环持股即使
        存在也不具备实际调查价值（太多跳数难以追踪）。

    Returns
    -------
    cycles : list[dict] — 每个环的详细信息（长度、节点、类型）
    scc_cycles : list[dict] — 每个含环 SCC 的汇总信息
    """
    print(f"[环路检测] 最大环长度 = {max_cycle_length}")

    # 找出所有大小 > 1 的 SCC（这些必然包含环路）
    scc_list = [
        (nodes, len(nodes))
        for nodes in nx.strongly_connected_components(G)
        if len(nodes) > 1
    ]
    scc_list.sort(key=lambda x: -x[1])  # 按 SCC 大小降序

    print(f"  含环 SCC (size>1): {len(scc_list)} 个")

    # 构建 SCC 汇总（不枚举具体环，速度快）
    scc_cycles = []
    for scc_nodes, size in scc_list:
        subg = G.subgraph(scc_nodes)
        types = Counter(G.nodes[n].get("primary_type", "?") for n in scc_nodes)
        countries = {G.nodes[n].get("country", "") for n in scc_nodes}

        scc_cycles.append({
            "scc_size": size,
            "node_count": len(scc_nodes),
            "edge_count": subg.number_of_edges(),
            "type_distribution": dict(types),
            "country_count": len(countries),
            "countries": sorted(countries),
            "sample_nodes": sorted(scc_nodes)[:10],  # 前 10 个节点（样本）
        })

    # 枚举简单环（限制长度，仅在小 SCC 上执行）
    cycles = []
    cycle_set = set()  # 用于环路去重（规范化为 sorted tuple）
    for scc_nodes, _ in scc_list:
        if len(scc_nodes) > 100:
            continue  # 大 SCC 跳过枚举，组合爆炸风险
        subg = G.subgraph(scc_nodes)
        try:
            # nx.simple_cycles 使用 Johnson's algorithm
            for cycle in nx.simple_cycles(subg):
                if len(cycle) > max_cycle_length:
                    continue
                # 去重：环的规范化表示（忽略起点和旋转方向）
                canonical = tuple(sorted(cycle))
                if canonical in cycle_set:
                    continue
                cycle_set.add(canonical)

                # 获取环中每个节点的类型
                cycle_types = [G.nodes[n].get("primary_type", "?") for n in cycle]
                cycles.append({
                    "length": len(cycle),
                    "nodes": cycle,
                    "node_types": cycle_types,
                })
        except Exception:
            pass  # 某些极端图结构可能导致枚举异常（如 self-loop 过多）

    cycles.sort(key=lambda x: x["length"])

    # 按环长度统计
    print(f"  检测到简单环: {len(cycles)} 个")
    for length, cnt in Counter(c["length"] for c in cycles).most_common():
        print(f"    长度 {length}: {cnt} 个")

    return cycles, scc_cycles


# ══════════════════════════════════════════════════════════════════════
# 6. EGO-NETWORK ANALYSIS
# ══════════════════════════════════════════════════════════════════════

def compute_ego_network_features(G, radius=2):
    """为每个公司节点提取 Ego-Network（自我中心网络）特征。

    Ego-Network = 以目标节点为中心、radius-hop 距离内的所有节点
    及其之间边组成的子图。

    对每个公司，计算其 radius-邻域内的：
      - 规模：节点数、边数、密度
      - 构成：Company / BO / Person 数量
      - 地理：涉及的国家数
      - 财务：邻域内总收入/均值（估计该公司的经济影响范围）

    性能优化：
      - 预转换无向图（避免每轮 BFS 都 on-the-fly 转换）
      - 使用 nx.ego_graph 函数（内部是优化过的 BFS）
      - 每 500 个节点打印一次进度（提供心理安全感）

    Parameters
    ----------
    G : nx.DiGraph
    radius : int — 邻域搜索跳数（默认 2，即"朋友的朋友"）

    Returns
    -------
    pd.DataFrame — 每行为一家公司的 Ego-Network 统计
    """
    print(f"[Ego-Network] 计算半径={radius} 的自我中心网络特征...")

    # 只分析公司节点（其他类型如 Person/BO 不做 ego-network）
    company_nodes = [
        n for n in G.nodes()
        if G.nodes[n].get("primary_type") in ("Company",)
    ]
    print(f"  目标公司节点: {len(company_nodes):,}")

    # 预转为无向图（避免重复转换，每次 O(V+E) 的开销）
    G_undirected = G.to_undirected()
    print(f"  无向图转换完成，开始遍历...")

    rows = []
    for i, company in enumerate(company_nodes):
        if i % 500 == 0:
            print(f"    进度: {i}/{len(company_nodes)}")

        # 提取 ego network（BFS 以 company 为源、radius 为深度）
        try:
            ego_graph = nx.ego_graph(
                G_undirected, company, radius=radius, center=True
            )
        except Exception:
            # 异常回退：仅包含公司本身
            ego_graph = G.subgraph({company})

        n_nodes = ego_graph.number_of_nodes()
        n_edges = ego_graph.number_of_edges()

        # 类型分布
        types = Counter(
            ego_graph.nodes[n].get("primary_type", "?") for n in ego_graph.nodes()
        )
        # 国家集合（排除空字符串）
        countries = {
            ego_graph.nodes[n].get("country", "") for n in ego_graph.nodes()
            if ego_graph.nodes[n].get("country")
        }

        # 财务：邻域内所有有 revenue 数据的节点
        revenues = []
        for n in ego_graph.nodes():
            rev = ego_graph.nodes[n].get("revenue_omu")
            if rev and not (isinstance(rev, float) and math.isnan(rev)):
                revenues.append(rev)

        # 密度
        density = (n_edges / (n_nodes * (n_nodes - 1))) if n_nodes > 1 else 0

        rows.append({
            "company_id": company,
            "ego_radius": radius,
            "ego_node_count": n_nodes,
            "ego_edge_count": n_edges,
            "ego_density": round(density, 6),
            "ego_company_count": types.get("Company", 0),
            "ego_bo_count": types.get("Beneficial Owner", 0),
            "ego_person_count": types.get("Person", 0),
            "ego_country_count": len(countries),
            "ego_revenue_total": sum(revenues) if revenues else float("nan"),
            "ego_revenue_mean": sum(revenues) / len(revenues) if revenues else float("nan"),
            "ego_revenue_count": len(revenues),  # 有收入数据的节点数
        })

    df = pd.DataFrame(rows)
    print(f"[Ego-Network] 完成，共 {len(df)} 行")
    return df


# ══════════════════════════════════════════════════════════════════════
# 7. STRUCTURAL ANOMALY FLAGGING
# ══════════════════════════════════════════════════════════════════════

def flag_structural_anomalies(topology_df):
    """基于拓扑特征标记结构异常节点。

    异常标记维度（每个维度都有业务解释）：

      1. high_in_control: 高入度 + 低出度 → 被多方控制
         业务含义：壳公司 — 多个 BO/公司投资一家公司
         典型的避税港中转站（资金从多路汇入成一路）

      2. high_out_control: 高出度 + 低入度 → 控制多方
         业务含义：核心控股公司 — 一家公司控制多家实体
         可能是合法的母子公司，也可能是非法的利益输送枢纽

      3. bridge_node: 高介数中心性
         业务含义：信息/控制流的必经节点 — "桥"
         如果这个节点被移除，两个集团之间就会断开联系
         这是犯罪分子常用的"防火墙"节点

      4. cycle_participant: 参与循环持股 (SCC size > 1)
         业务含义：A→B→C→A 的环形控制链
         常被用于隐藏最终受益人、逃避监管

      5. small_component_hub: 小分量中的高连接节点
         业务含义：在小商业集团中占据核心地位的节点
         可能是刚刚形成的壳公司网络（规模尚小但结构可疑）

    阈值选择：
      使用 95 分位数而非硬编码数字 — 对不同的数据集鲁棒。
      95 分位数意味着标记了约 5% 的最极端节点。

    Returns
    -------
    pd.DataFrame — 添加了 anomaly_flag, anomaly_reasons, anomaly_score 列
    """
    df = topology_df.copy()

    # 使用 95 分位数作为"极端"的阈值（数据驱动，不依赖硬编码）
    in_deg_95 = df["in_degree"].quantile(0.95)
    out_deg_95 = df["out_degree"].quantile(0.95)
    btwn_95 = df["betweenness"].quantile(0.95)

    reasons = []
    flags = []
    for _, row in df.iterrows():
        node_reasons = []

        # 1) 被多方控制（壳公司特征）
        #    入度极高 + 出度极低 = 只被投资、不投资别人
        if row["in_degree"] > in_deg_95 and row["out_degree"] < 2:
            node_reasons.append("high_in_control: 被多方控制，疑似壳公司")

        # 2) 控制多方（核心控股特征）
        #    出度极高 + 入度极低 = 主要投资别人、不被别人投资
        if row["out_degree"] > out_deg_95 and row["in_degree"] < 3:
            node_reasons.append("high_out_control: 控制多方，疑似核心控股")

        # 3) 桥梁节点（信息流关键通路）
        #    介数中心性极高 = 大量最短路径经过此节点
        if row["betweenness"] > btwn_95:
            node_reasons.append("bridge_node: 高介数中心性，网络关键通路")

        # 4) 循环持股参与者
        if row.get("in_cycle", False):
            node_reasons.append("cycle_participant: 参与循环持股")

        # 5) 小分量中的 hub（可能刚形成的壳公司网络）
        if row["wcc_size"] < 30 and row["degree"] > 10:
            node_reasons.append("small_component_hub: 小集团中的高度数节点")

        # 将原因列表用 "; " 连接（方便 Excel 直接筛选）
        reasons.append("; ".join(node_reasons) if node_reasons else "")
        flags.append(bool(node_reasons))

    df["anomaly_flag"] = flags
    df["anomaly_reasons"] = reasons
    # anomaly_score = 命中的异常维度数（0-5，越高越异常）
    df["anomaly_score"] = df["anomaly_reasons"].apply(
        lambda x: len(x.split("; ")) if x else 0
    )

    anomaly_count = df["anomaly_flag"].sum()
    print(f"[异常标记] {anomaly_count:,} / {len(df):,} 节点被标记为结构异常 "
          f"({anomaly_count / len(df) * 100:.1f}%)")

    return df


# ══════════════════════════════════════════════════════════════════════
# 8. EXPORT
# ══════════════════════════════════════════════════════════════════════

def export_results(topology_df, cycle_report, scc_report, ego_df, component_stats):
    """导出所有分析结果到 output/ 目录。

    输出 5 个文件：
      1. topology_features.csv    — 每个节点的拓扑特征表
      2. cycle_report.json        — 环路检测报告（含 SCC 汇总和具体环）
      3. ego_network_stats.csv    — 每家公司的 Ego-Network 统计
      4. component_statistics.csv — 连通分量统计
      5. structural_anomalies.csv — 仅异常节点（供可视化工具筛选）
    """
    print("\n" + "=" * 60)
    print("  导出结果")
    print("=" * 60)

    # 1) 拓扑特征表（完整，含所有节点）
    path = OUTPUT_DIR / "topology_features.csv"
    topology_df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  ✓ topology_features.csv ({len(topology_df):,} 行)")

    # 2) 环路检测报告
    #    为控制 JSON 文件大小，每个环只保留前 20 个节点
    path = OUTPUT_DIR / "cycle_report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "total_cycles": len(cycle_report),
            "cycle_length_distribution": dict(
                Counter(c["length"] for c in cycle_report)
            ),
            "scc_with_cycles": scc_report,
            "cycles": [
                {**c, "nodes": c["nodes"][:20]}  # 截断长环的节点列表
                for c in cycle_report[:200]       # 最多保存 200 个环
            ],
        }, f, indent=2, ensure_ascii=False)
    print(f"  ✓ cycle_report.json ({len(cycle_report)} 个环)")

    # 3) Ego-Network 统计
    path = OUTPUT_DIR / "ego_network_stats.csv"
    ego_df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  ✓ ego_network_stats.csv ({len(ego_df):,} 行)")

    # 4) 连通分量统计
    path = OUTPUT_DIR / "component_statistics.csv"
    pd.DataFrame(component_stats).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  ✓ component_statistics.csv ({len(component_stats)} 个分量)")

    # 5) 仅异常节点（供可视化工具如 Gephi/Tableau 导入）
    anomaly_df = topology_df[topology_df["anomaly_flag"] == True].copy()
    path = OUTPUT_DIR / "structural_anomalies.csv"
    anomaly_df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  ✓ structural_anomalies.csv ({len(anomaly_df):,} 个异常节点)")

    print(f"\n  所有输出文件保存在: {OUTPUT_DIR}")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  方向一：图拓扑结构与连通性预处理")
    print("  VAST 2023 MC3 — 结构异常挖掘")
    print("=" * 70)

    # 1. 加载数据
    nodes, links = load_data()

    # 2. 构建有向图（仅保留所有权/控制权关系）
    G = build_directed_graph(nodes, links)

    # 3. 连通分量分析（WCC = 商业集团, SCC = 循环结构）
    wcc_map, scc_map, component_stats = compute_connected_components(G)

    # 4. 节点拓扑特征（度数、中心性、连通分量、邻域熵）
    topology_df = compute_node_topology_features(G, wcc_map, scc_map)

    # 5. 环路检测（SCC 分析 + 简单环枚举）
    cycles, scc_cycles = detect_cycles(G, max_cycle_length=8)

    # 6. Ego-Network 分析（radius=1，即仅直接邻居）
    ego_df = compute_ego_network_features(G, radius=1)

    # 7. 结构异常标记（基于分位数阈值，5 个异常维度）
    topology_df = flag_structural_anomalies(topology_df)

    # 8. 导出
    export_results(topology_df, cycles, scc_cycles, ego_df, component_stats)

    print("\n" + "=" * 70)
    print("  方向一处理完成！")
    print(f"  输出目录: {OUTPUT_DIR}")
    print(f"  可用于: 交互式图浏览、节点筛选、异常定位")
    print("=" * 70)


if __name__ == "__main__":
    main()
