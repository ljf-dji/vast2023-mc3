"""
Data cleaning functions for CatchNet knowledge graph.

Key insight（关键发现）:
  The node list contains only ORGANIZATIONS (Companies, Beneficial Owner firms,
  Company Contact firms). Individual PEOPLE appear ONLY as link targets, never
  as nodes. Additionally, some link sources reference organizations not in the
  node catalog.

这种"节点目录不完整"的现象在真实世界知识图谱中很常见：
  - 数据录入时以公司为中心视角，自然人作为关系终点
  - 一些被引用的公司因为数据来源限制没能被收录进节点目录

We handle this by:
  1. Cleaning existing nodes (revenue type coercion, product normalization)
  2. Extracting all person names from link targets
  3. Creating implicit "Person" nodes for them (保证图的完整性)
  4. Creating placeholder nodes for unknown link sources
  5. Deduplicating links (移除重复的三元组)
"""

import re
from collections import defaultdict


def clean_revenue(value):
    """Coerce revenue to float. Returns NaN for non-numeric values like 'Unknown'.

    为什么需要这个函数？
      - MC3 数据中 revenue 字段是混合类型：有的是数值，有的是 "Unknown" 字符串
      - 后续特征工程需要对收入做统计（均值、中位数、对数值处理等）
      - 将 "Unknown" 统一为 NaN 是业界标准做法（pandas/numpy 的缺失值体系）

    处理优先级：
      1. None → NaN（无数据）
      2. 已是 int/float → 直接转为 float
      3. 字符串 "Unknown" / 空串 → NaN（明确表示未知）
      4. 带货币符号/千分位的字符串 → 清洗后尝试解析
      5. 以上均失败 → NaN（容错）

    Examples:
      None → NaN
      123456 → 123456.0
      "Unknown" → NaN
      "$1,234,567" → 1234567.0
    """
    if value is None:
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        value = value.strip()
        if value.lower() == "unknown" or value == "":
            return float("nan")
        # 移除非数值字符（$、,、空格等），保留数字、负号、小数点
        cleaned = re.sub(r"[^\d.\-]", "", value)
        try:
            return float(cleaned)
        except ValueError:
            return float("nan")
    return float("nan")


def clean_product_services(value):
    """Normalize product_services string.

    操作：
      - 空值/None → None（统一缺失表示）
      - "Unknown" → None（与缺失等价）
      - 压缩多余空白（合并多个空格为一个）

    为什么保留原始大小写？
      产品描述中的大小写可能携带语义（如 "Tuna" vs "TUNA" 品牌），
      后续的 seafood_score 计算会统一转小写再匹配，不影响分析。
    """
    if not value:
        return None
    value = value.strip()
    if value.lower() == "unknown":
        return None
    # \s+ 匹配任意空白字符（空格、制表符、换行），压缩为一个空格
    value = re.sub(r"\s+", " ", value)
    return value


def clean_node(n):
    """Apply all cleaning transformations to a single node dict.

    _raw_revenue 字段的作用：
      保留清洗前的原始值，供 resolver.py 在合并实体时参考。
      例如：两个记录的 revenue 分别是 "Unknown" 和 500000，
      合并时收入取 500000（因为 "Unknown" 不含信息）。
    """
    return {
        "id": n["id"].strip() if n["id"] else n["id"],
        "type": n["type"],
        "country": n["country"],
        "revenue_omu": clean_revenue(n.get("revenue_omu")),
        "product_services": clean_product_services(n.get("product_services")),
        "_raw_revenue": n.get("revenue_omu"),  # 保留原始值供合并阶段参考
    }


def clean_nodes(nodes):
    """Clean all nodes."""
    return [clean_node(n) for n in nodes]


def extract_implicit_nodes(links, existing_node_ids):
    """Find all entities referenced in links that are NOT in the node catalog.

    遍历所有边的 source 和 target，找出不在节点目录中的实体。
    这些"隐式节点"分为两类：
      1. implicit_sources: 作为边起点但不属于节点目录 → 通常是未收录的组织
      2. implicit_targets: 作为边终点但不属于节点目录 → 几乎全是自然人

    为什么这很重要？
      NetworkX 在添加边时要求两端节点都存在。如果边指向不存在的节点，
      要么丢弃这条边（丢失信息），要么创建占位节点（保留信息，推荐后者）。

    Returns
    -------
    implicit_sources : set of str
        未收录的组织名（作为 link source 出现）
    implicit_targets : set of str
        未收录的人名（作为 link target 出现，绝大多数是 Person）
    """
    implicit_sources = set()
    implicit_targets = set()

    for lk in links:
        src = lk["source"]
        tgt = lk["target"]
        if src not in existing_node_ids:
            implicit_sources.add(src)
        if tgt not in existing_node_ids:
            implicit_targets.add(tgt)

    return implicit_sources, implicit_targets


def create_person_nodes(person_names):
    """Create minimal node dicts for individual people found in link targets.

    这些人的节点信息非常有限 — 没有 country、revenue、product_services。
    它们仅作为关系端点存在，目的是：
      1. 保持图的连通性（不会因为缺少节点而丢弃边）
      2. 提供节点类型标签（"Person"）供特征工程使用
      3. 让受益所有权链路可以完整追踪（Company → BO → Person）

    注意：人名不做实体消歧 — 不同公司可能有同名联系人，但在缺乏更多
          区分信息的情况下，我们不能假设同名即同人。
    """
    nodes = []
    for name in person_names:
        nodes.append({
            "id": name,
            "type": "Person",         # 标记为自然人
            "country": None,          # 没有国家信息
            "revenue_omu": float("nan"),  # 没有收入数据
            "product_services": None,
            "_raw_revenue": None,
        })
    return nodes


def create_placeholder_org_nodes(org_names):
    """Create placeholder node dicts for organization names found only as
    link sources (not in the node catalog).

    场景：边 A→B 的 source A 指向一家公司，但该公司不在原始节点目录中。
    可能是数据集的覆盖范围问题，或者该公司属于另一个辖区。

    type='Unknown Org' 标记表示"我们知道这是一家组织，但不清楚具体类型"。
    后续分析中这些节点的权重会低于完整信息的节点。

    注意：这些占位节点在 resolver.py 中不会与已有节点合并，
          因为它们本来就不在原始节点目录中，没有重复记录需要消歧。
    """
    nodes = []
    for name in org_names:
        nodes.append({
            "id": name,
            "type": "Unknown Org",    # 标记为未知类型组织
            "country": None,
            "revenue_omu": float("nan"),
            "product_services": None,
            "_raw_revenue": None,
        })
    return nodes


def clean_links(links, all_node_ids):
    """Remove duplicate links only.

    为什么不过滤 dangling edges（悬挂边）？
      在 call 这个函数之前，我们已经通过 extract_implicit_nodes +
      create_person_nodes + create_placeholder_org_nodes 补全了所有隐式节点。
      因此 all_node_ids 已经是一个完整的端点集合，理论上不存在悬挂边。

    去重策略：
      以 (source, target, type) 三元组为唯一键。
      这是保守策略 — 只去重完全相同的边。
      在 multigraph 场景中，不同 type 的同节点对边被视为不同边保留。

    Returns
    -------
    cleaned : list[dict]，去重后的边列表
    """
    seen = set()
    cleaned = []
    removed_dup = 0

    for lk in links:
        src = lk["source"]
        tgt = lk["target"]

        # 安全检查：两端节点必须存在于补全后的节点空间
        if src not in all_node_ids or tgt not in all_node_ids:
            continue

        key = (src, tgt, lk["type"])
        if key in seen:
            removed_dup += 1
            continue
        seen.add(key)

        cleaned.append({
            "source": src,
            "target": tgt,
            "type": lk["type"],
        })

    print(f"  Link cleaning: removed {removed_dup} duplicate "
          f"— {len(cleaned)} remaining")
    return cleaned
