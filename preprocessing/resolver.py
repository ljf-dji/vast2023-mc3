"""
Entity resolution for CatchNet knowledge graph.

处理三类节点的合并策略各不相同：

  1. Organization nodes (Company, BO, Contact, Unknown Org):
     来自原始节点目录，可能存在重复记录。
     同一实体可能以不同 type 多次出现（如 "Jones LLC" 同时为 Company + BO）。
     Resolution: 按 (name, country) 合并。同国同名即同一实体。

  2. Person nodes (从 link targets 提取的自然人):
     来自 cleaner.py 的 create_person_nodes()。
     保持原样 — 没有 country/revenue 等信息可供消歧，
     且同名不同人的情况很常见，强行合并会造成信息损失。

  3. Unknown Org nodes (从 link sources 提取的未收录组织):
     cleaner.py 创建的占位节点。
     保持原样 — 没有足够属性进行可靠消歧。

设计理念：
  这是"确定性消歧"（Deterministic Resolution）—— 仅基于完全匹配的
  (名称, 国家) 对进行合并。更激进的模糊匹配（如相似度 > 0.85 的合并）
  留给方向三/entity_resolution.py 处理。
"""

from collections import defaultdict


# ── 类型优先级 ─────────────────────────────────────────────────────────
# 当一个实体同时有多个 type 时，按此优先级选择 primary_type。
# 数值越小优先级越高。Company 优先于 BO，因为公司是核心实体。
# Person 优先级最低 — 通常不会出现 Person 与其他类型重叠的情况。
TYPE_PRIORITY = {
    "Company": 1,
    "Beneficial Owner": 2,
    "Company Contacts": 3,
    "Unknown Org": 4,
    "Person": 5,
}


def resolve_entities(nodes):
    """Merge duplicate organization records into resolved entities.

    Strategy（分类型处理）:
    - Organization nodes (Company, BO, Contact, Unknown Org):
      按 (name, country) 为键合并。同国同名 = 同一实体。
      合并时：收入取最大值（最保守估计），产品描述合并去重，保留所有角色。
    - Person nodes: 按 (name, "__person__") 为键保留，不做跨国家合并。
      因为 Person 节点没有 country 属性，使用特殊标记 "__person__"
      与组织节点的 country 键区分开。

    为什么按 (name, country) 而不是仅按 name？
      "Global Fisheries" 在 Panama 和 "Global Fisheries" 在 Norway
      可能是两家完全不同的公司（或者母子公司但不同法律实体）。
      为了避免错误合并，需要 country 也一致。

    Returns
    -------
    resolved : dict
        Keyed by (name, country or "__person__"), value is merged entity dict.
    entities : list[dict]
        Flat list——resolved entities with 'roles' field (all original types).
    """
    groups = defaultdict(list)

    # Step 1: 分组 — 按 (name, country) 将同一实体的多条记录聚合
    for n in nodes:
        ntype = n["type"]
        if ntype == "Person":
            # Person 节点：以 (name, 特殊标记) 为键
            # 不做同名合并，因为同名不同人的概率高
            key = (n["id"], "__person__")
        else:
            # Organization 节点：以 (name, country) 为键
            key = (n["id"], n["country"])
        groups[key].append(n)

    # Step 2: 合并 — 将每组记录聚合为一个实体
    resolved = {}
    for (name, country_key), records in groups.items():
        all_types = set()
        revenues = []
        products = set()
        raw_revenues = []

        for r in records:
            all_types.add(r["type"])

            # 收集所有有效 revenue 值（排除 NaN）
            rev = r.get("revenue_omu")
            if rev is not None and not (isinstance(rev, float) and str(rev) == "nan"):
                revenues.append(rev)

            # 收集原始 revenue 字符串（用于回退）
            raw = r.get("_raw_revenue")
            if raw is not None and raw != "Unknown":
                raw_revenues.append(raw)

            # 收集产品描述（去重）
            ps = r.get("product_services")
            if ps:
                products.add(ps)

        # 选择主类型（优先级最高的那个）
        primary_type = min(all_types, key=lambda t: TYPE_PRIORITY.get(t, 99))

        # 选择最有信息量的收入值
        # 策略：优先取最大数值收入，如果没有则取原始字符串，都没有则 NaN
        best_rev = max(revenues) if revenues else float("nan")
        if not revenues and raw_revenues:
            # 没有可解析数值但有原始字符串 → 尝试使用第一个
            best_rev = raw_revenues[0]

        # 产品描述合并（用 " | " 分隔，方便人工阅读）
        best_products = " | ".join(sorted(products)) if products else None

        # Person 节点的 country 特殊处理
        actual_country = None if country_key == "__person__" else country_key

        entity = {
            "id": name,
            "country": actual_country,
            "primary_type": primary_type,
            "roles": sorted(all_types),     # 该实体承担的所有角色
            "revenue_omu": best_rev,
            "product_services": best_products,
            "record_count": len(records),   # 原始记录数（>1 表示发生了去重）
            "is_multi_role": len(all_types) > 1,  # 多角色标记
        }

        resolved[(name, country_key)] = entity

    entities = list(resolved.values())
    return resolved, entities


def summarize_resolution(nodes_before, entities_after):
    """Print summary of entity resolution.

    输出关键指标：
      - 去重效果（删除了多少条重复记录）
      - 多角色实体数量（同一个实体同时是 Company + BO 等）
      - 跨国实体数量（同名实体出现在多个国家）
      - 按 primary_type 的类型分布
    """
    removed = len(nodes_before) - len(entities_after)
    multi = sum(1 for e in entities_after if e["is_multi_role"])

    # 检测跨国同名实体（同一个名称出现在多个国家）
    # 这些实体可能是有意为之的不同法律实体，也可能是数据问题
    country_sets = defaultdict(set)
    for e in entities_after:
        if e["country"]:
            country_sets[e["id"]].add(e["country"])
    cross = sum(1 for cs in country_sets.values() if len(cs) > 1)

    # 类型分布
    from collections import Counter
    type_dist = Counter(e["primary_type"] for e in entities_after)

    print(f"  Entity resolution: {len(nodes_before)} records -> "
          f"{len(entities_after)} entities "
          f"(removed {removed} duplicates)")
    print(f"  Multi-role entities: {multi}")
    print(f"  Cross-country names: {cross}")
    print(f"  By type: {dict(type_dist)}")
