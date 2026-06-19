"""
方向三：基于实体消歧与清洗的预处理（侧重脏数据与关联修复）
=============================================================

设计意图：
  知识图谱中常存在由于拼写错误、缩写差异导致的实体重复问题
  （例如 "Global Seafoods Ltd." 和 "Global Seafoods" 指代同一实体）。
  清洗这些实体能避免虚假图连接，恢复隐藏的深层关联。

核心功能：
  1. 文本标准化清理（去标点、小写、移除公司后缀）
  2. 模糊匹配（rapidfuzz / difflib 计算编辑距离相似度）
  3. 为高度相似节点分配统一标准 ID (canonical_id)
  4. 更新边列表，替换/删除重复边和自环
  5. 输出消歧报告（合并统计、映射表）

与 preprocessing/cleaner.py + resolver.py 的差异：
  - resolver.py 仅合并完全相同名称+国家的记录
  - 本模块进一步处理拼写变体 / 缩写差异（如 "Ltd." vs "Limited"）
  - 本模块使用模糊匹配来发现相似但非完全相同的实体名

输入：preprocessing/output/clean_nodes.json + clean_links.json
输出：方向三/output/resolved_nodes.json + resolved_links.json + resolution_report.json
"""

import json
import re
import math
import sys
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime
from typing import List, Dict, Set, Tuple, Optional

import numpy as np
import pandas as pd

# 尝试导入 rapidfuzz（更快），否则回退到 difflib
try:
    from rapidfuzz import fuzz, process
    HAS_RAPIDFUZZ = True
except ImportError:
    from difflib import SequenceMatcher
    HAS_RAPIDFUZZ = False
    print("[警告] rapidfuzz 未安装，使用 difflib（较慢）。"
          "建议: pip install rapidfuzz")

# ── Paths (dynamically computed from script location) ───────────────
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT))
from shared_config import (  # noqa: E402
    CLEAN_NODES_JSON, CLEAN_LINKS_JSON,
    SIMILARITY_THRESHOLD, SAME_TYPE_ONLY, SAME_COUNTRY_ONLY,
)
CLEAN_NODES = CLEAN_NODES_JSON
CLEAN_LINKS = CLEAN_LINKS_JSON

# ── 消歧配置 (从 shared_config 导入) ──
# SIMILARITY_THRESHOLD  = 0.85  — 只有 token_sort_ratio ≥ 该值才视为同一实体
# SAME_TYPE_ONLY        = True  — 只比较同类型节点（避免 Company vs Person）
# SAME_COUNTRY_ONLY     = True  — 只比较同国家节点（不同国家的同名公司是不同实体）

# ══════════════════════════════════════════════════════════════════════
# 公司后缀列表（文本标准化时剥离，暴露出"骨架名称"）
# ══════════════════════════════════════════════════════════════════════
# 覆盖了数据中出现的英/德/法/西/意/荷/瑞典语公司法律后缀，
# 按语言来源分组以便维护。标准化时按长度降序匹配，避免
# "Limited" 在 "Limited Liability Company" 之前被部分剥离。
COMPANY_SUFFIXES = [
    "limited liability company", "limited liability co",
    "limited", "ltd", "ltd.", "l l c", "llc", "llc.",
    "incorporated", "inc", "inc.",
    "corporation", "corp", "corp.",
    "company", "co", "co.",
    "public limited company", "plc", "plc.",
    "gesellschaft mit beschränkter haftung", "gmbh", "gmbh & co kg",
    "gesellschaft mit beschrankter haftung",
    "société anonyme", "s.a.", "s a", "sa",
    "societe anonyme", "s.a. de c.v.", "s.a. de c.v",
    "sociedad anónima", "sociedad anonima",
    "società per azioni", "s.p.a.", "spa",
    "societa per azioni",
    "proprietary limited", "pty ltd", "pty. ltd.",
    "private limited", "pvt ltd", "pvt. ltd.",
    "limited partnership", "lp", "l.p.",
    "sociedad de responsabilidad limitada", "s de rl",
    "aktiebolag", "ab",
    "aktiengesellschaft", "ag",
    "besloten vennootschap", "bv",
    "naamloze vennootschap", "nv",
    "sociedad limitada", "sl",
    "einsatzgruppen", "eg",
    "limited liability partnership", "llp",
    "& co", "and company", "and co",
]


# ══════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ══════════════════════════════════════════════════════════════════════

def load_data() -> Tuple[List[Dict], List[Dict]]:
    """加载清洗后的节点和边数据。

    数据来源：preprocessing/output/clean_nodes.json + clean_links.json
    这两个文件由 preprocessing 流水线生成，已经通过了标准化、去重、
    类型推断等步骤，本模块在其基础上进一步做模糊消歧。
    """
    with open(CLEAN_NODES, "r", encoding="utf-8") as f:
        nodes = json.load(f)
    with open(CLEAN_LINKS, "r", encoding="utf-8") as f:
        links = json.load(f)
    print(f"[加载] 节点: {len(nodes):,}, 边: {len(links):,}")
    return nodes, links


# ══════════════════════════════════════════════════════════════════════
# 2. TEXT NORMALIZATION (文本标准化)
# ══════════════════════════════════════════════════════════════════════

def normalize_entity_name(name: str) -> str:
    """对企业名/人名进行标准化清理，暴露出"骨架名称"供模糊匹配。

    标准化流水线（按顺序执行，每一步为下一步做准备）：

    1. 转小写 → 消除大小写差异
    2. 剥离括号内容 "(...)" "[...]" → 去除补充说明（如部门名、别名）
    3. 标点 → 空格 → 消除标点对 token 匹配的干扰
    4. 连字符 → 空格 → "Smith-Jones" 变为 "Smith Jones"
    5. 压缩连续空格 → 保证 token 拆分一致
    6. 剥离公司后缀 → 核心步骤："Global Seafoods Ltd" → "Global Seafoods"
       - 按后缀长度降序匹配，防止 "Limited Liability Company" 被
         "Limited" 部分匹配后残留 " Liability Company"
    7. 最终空白清理

    为什么第 8 步（去除单字母）被注释掉？
      有些公司的骨架名称中确实包含有意义的单字母缩写（如 "A B C Trading"），
      去除它们会导致误匹配反而恶化。保留单字母比误删更安全。

    Returns
    -------
    str 标准化后的"骨架名称"（只保留核心词）
    """
    if not name:
        return ""

    # ── 1) 大小写归一化 ──
    name = name.lower().strip()

    # ── 2) 剥离括号及其中内容 ──
    # "(formerly X)", "[subsidiary of Y]" 等对实体识别无帮助
    name = re.sub(r"\([^)]*\)", " ", name)
    name = re.sub(r"\[[^\]]*\]", " ", name)

    # ── 3) 标点 → 空格 ──
    # 保留的字符集：[a-z0-9\s]，其余全部替换为空格
    name = re.sub(r"[,.;:!?'\"&@#\$%\^\*\+=\\/\|<>~`]", " ", name)

    # ── 4) 连字符处理 ──
    # 保守策略：统一替换为空格。复合名 "Smith-Jones" 变成两个 token，
    # 比保持为一个 token 更容易与 "Smith Jones" 匹配。
    name = re.sub(r"-", " ", name)

    # ── 5) 压缩连续空格 ──
    name = re.sub(r"\s+", " ", name).strip()

    # ── 6) 剥离公司法律后缀（核心步骤）──
    # 按长度降序排序：先匹配 "limited liability company"（28 字符），
    # 再匹配 "limited"（7 字符），避免长后缀被短后缀部分截断。
    sorted_suffixes = sorted(COMPANY_SUFFIXES, key=len, reverse=True)
    for suffix in sorted_suffixes:
        pattern = r"\b" + re.escape(suffix) + r"\b"  # \b 词边界防止误删
        name = re.sub(pattern, "", name)

    # ── 7) 清理操作产生的多余空白 ──
    name = re.sub(r"\s+", " ", name).strip()

    # ── 8) 单字母剥离（已禁用，原因见 docstring）──
    # name = re.sub(r"\b[a-z]\b", "", name)
    name = re.sub(r"\s+", " ", name).strip()

    return name


# ══════════════════════════════════════════════════════════════════════
# 3. SIMILARITY COMPUTATION (相似度计算)
# ══════════════════════════════════════════════════════════════════════

def compute_similarity(name1: str, name2: str) -> float:
    """计算两个名称之间的相似度 (0.0 ~ 1.0)。

    使用 token_sort_ratio 而非简单的字符级 ratio，原因：
      - 字符级 ratio 对词序敏感："Global Seafoods Ltd" vs "Seafoods Global"
        即使核心词相同，词序不同也会得到低分。
      - token_sort_ratio 先将字符串拆分为 token（词），排序后再比对，
        对词序变化具有鲁棒性。
      - 这对 VAST 数据尤为重要，因为许多公司名只是词序不同
        （如 "Norwegian Fish Export Corp" vs "Fish Export Norwegian Corp"）。

    rapidfuzz vs difflib:
      - rapidfuzz: C++ 实现，快 10-50x，提供 token_sort_ratio 原生支持
      - difflib: Python 标准库，只有 SequenceMatcher.ratio()，回退方案

    Returns
    -------
    float 归一化相似度（0.0 = 完全不相似，1.0 = 完全相同）
    """
    if HAS_RAPIDFUZZ:
        # token_sort_ratio: tokenize → 排序 → 比对（词序无关）
        # 返回值 0-100，需除以 100 归一化
        return fuzz.token_sort_ratio(name1, name2) / 100.0
    else:
        # difflib SequenceMatcher: 最长公共子序列比例
        # 对词序敏感，精度不如 token_sort_ratio，但无需安装额外库
        return SequenceMatcher(None, name1, name2).ratio()


# ══════════════════════════════════════════════════════════════════════
# 4. DUPLICATE DETECTION (重复检测)
# ══════════════════════════════════════════════════════════════════════

def detect_duplicates(
    nodes: List[Dict],
    threshold: float = SIMILARITY_THRESHOLD,
) -> Tuple[Dict[str, str], List[Dict]]:
    """检测并聚类高度相似的节点。

    算法策略（分块比对以控制 O(n²) 复杂度）：
    1. 计算所有节点的标准化名称
    2. 按 country + primary_type 分桶（避免不必要的跨桶比对）
    3. 在每个桶内，对标准化名称进行两两比对
    4. 使用 Union-Find (Disjoint Set) 将相似度 > threshold 的节点聚类
    5. 每个聚类选择一个"代表 ID"作为 canonical_id

    Returns
    -------
    canonical_map : dict, 原始 id → canonical_id
    merge_groups : list[dict], 每个合并组的详情
    """
    print(f"\n[重复检测] 阈值 = {threshold}")
    print(f"  模糊匹配库: {'rapidfuzz' if HAS_RAPIDFUZZ else 'difflib'}")

    # ── Step 1: 计算标准化名称 ──
    print("  计算标准化名称...")
    id_to_normalized = {}
    id_to_node = {}
    for n in nodes:
        nid = n["id"]
        norm = normalize_entity_name(nid)
        id_to_normalized[nid] = norm
        id_to_node[nid] = n

    # ── Step 2: 分桶（跳过 Person 类型——人名无需模糊消歧）──
    print("  构建比对桶...")
    buckets = defaultdict(list)
    person_ids = set()
    for n in nodes:
        ntype = n.get("primary_type", "Unknown") if SAME_TYPE_ONLY else "ALL"
        # Person 类型不做模糊匹配（人名重复无意义，且数量巨大导致 O(n²) 爆炸）
        if ntype == "Person":
            person_ids.add(n["id"])
            continue
        country = n.get("country", "") if SAME_COUNTRY_ONLY else "ALL"
        if not country:
            country = "__NONE__"
        bucket_key = (ntype, country)
        buckets[bucket_key].append(n["id"])
    if person_ids:
        print(f"  跳过 {len(person_ids):,} 个 Person 节点（人名不做模糊消歧）")

    bucket_sizes = {k: len(v) for k, v in buckets.items()}
    print(f"  桶数量: {len(buckets)}, "
          f"最大桶: {max(bucket_sizes.values()):,} 个节点")

    # ── Step 3: Union-Find (Disjoint Set Union) ──
    # 用于高效管理合并聚类：
    #   - find(x): 查找 x 所属聚类的根节点（带路径压缩，摊还 O(α(n))）
    #   - union(x,y): 合并两个聚类（按秩优化，避免树退化为链表）
    # 为什么用 Union-Find 而非传递闭包？
    #   A≈B 且 B≈C 时，A、B、C 应属同一聚类。简单的一对一映射无法表达
    #   这种传递关系，而 Union-Find 天然支持。
    parent = {n["id"]: n["id"] for n in nodes}
    rank = {n["id"]: 0 for n in nodes}

    def find(x):
        """路径压缩查找：一路回溯时将沿途节点直接挂到根上。"""
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # 跳过一代，加速后续查找
            x = parent[x]
        return x

    def union(x, y):
        """按秩合并：总是将较矮的树挂到较高的树下，保持平衡。"""
        rx, ry = find(x), find(y)
        if rx == ry:
            return
        # rank 小的树并入 rank 大的树
        if rank[rx] < rank[ry]:
            parent[rx] = ry
        elif rank[rx] > rank[ry]:
            parent[ry] = rx
        else:
            parent[ry] = rx
            rank[rx] += 1

    # ── Step 4: 桶内比对 ──
    # 复杂度分析：
    #   朴素的全局两两比对是 O(N²)（~76M 对，不可行）。
    #   分桶后复杂度 = Σ(bucket_size²)，最大桶（Company+ZH）约 8,000 节点，
    #   加上长度预过滤和完全相等快速路径，实际比对次数远小于理论值。
    #
    # 长度预过滤（第 2 道防线，在完全相等检查之后）：
    #   如果两个骨架名称长度差异超过较长者的一半，它们不可能
    #   是同一实体的变体（如 "Global Seafoods" vs "A Very Long Company Name Inc"），
    #   直接跳过节省计算。这是启发式规则，可能会有极少漏网之鱼。

    # 预估总比对次数（用于进度显示）
    total_pairs_est = sum(
        len(id_list) * (len(id_list) - 1) // 2
        for id_list in buckets.values() if len(id_list) >= 2
    )
    print(f"  预估总比对次数: {total_pairs_est:,.0f}，开始比对...")
    comparisons = 0
    merges = 0
    progress_milestones = {i for i in range(0, total_pairs_est + 1, max(1, total_pairs_est // 20))}
    for bucket_key, id_list in buckets.items():
        n_ids = len(id_list)
        if n_ids < 2:
            continue

        for i in range(n_ids):
            id_i = id_list[i]
            norm_i = id_to_normalized[id_i]

            for j in range(i + 1, n_ids):
                id_j = id_list[j]
                norm_j = id_to_normalized[id_j]

                # 快速路径：标准化后完全相同 → 直接合并，无需计算相似度
                # 例如 "Global Seafoods Ltd" 和 "Global Seafoods Inc" 去后缀后都是
                # "global seafoods"，直接判定为同一实体。
                if norm_i == norm_j:
                    union(id_i, id_j)
                    merges += 1
                    continue

                # 长度预过滤：差异超过 50% → 不可能相似，跳过
                # 例如 len("global seafoods")=16, len("norwegian fish export corp")=27
                # diff=11 > 27*0.5=13.5 → 不跳过（仍有可能）
                # 例如 len("a")=1, len("global seafoods")=16 → diff=15 > 8 → 跳过
                len_diff = abs(len(norm_i) - len(norm_j))
                if len_diff > max(len(norm_i), len(norm_j)) * 0.5:
                    continue

                # 无法快速判定 → 计算模糊相似度（最昂贵的步骤）
                comparisons += 1
                sim = compute_similarity(norm_i, norm_j)
                if sim >= threshold:
                    union(id_i, id_j)
                    merges += 1

                # 进度提示：每完成 5% 输出一次
                if comparisons in progress_milestones:
                    pct = comparisons * 100 // total_pairs_est
                    print(f"    进度: {comparisons:,} / {total_pairs_est:,} ({pct}%), "
                          f"合并: {merges:,}")

        # 桶处理完毕（静默，避免刷屏）
        if bucket_key[0] in ("Company", "ALL"):
            pass

    print(f"  实际比对次数: {comparisons:,}, 合并操作: {merges:,}")

    # ── Step 5: 从 Union-Find 森林构建 canonical 映射 ──
    # 将所有节点按根（representative）分组，每组即为一个等价聚类
    clusters = defaultdict(list)
    for nid in parent:
        root = find(nid)
        clusters[root].append(nid)

    canonical_map = {}
    merge_groups = []
    merged_count = 0

    for root, member_ids in clusters.items():
        # 孤立节点：无需合并，canonical_id 就是自己
        if len(member_ids) == 1:
            canonical_map[member_ids[0]] = member_ids[0]
            continue

        # 聚类中选一个"最佳代表"作为 canonical_id。
        # 选择逻辑在 _select_canonical 中：优先 Company 类型、长名称、有 revenue。
        best = _select_canonical(member_ids, id_to_node)
        for mid in member_ids:
            canonical_map[mid] = best
        merged_count += len(member_ids) - 1

        # 记录合并组详情，供人工审核和报告
        merge_groups.append({
            "canonical_id": best,
            "member_count": len(member_ids),
            "members": sorted(member_ids),
            "normalized_names": {mid: id_to_normalized[mid] for mid in member_ids},
            "types": list({id_to_node[mid].get("primary_type") for mid in member_ids}),
            "countries": list({id_to_node[mid].get("country") for mid in member_ids}),
        })

    # 按成员数降序，最大的合并组排在最前面（重点关注）
    merge_groups.sort(key=lambda g: -g["member_count"])

    print(f"  合并的记录: {merged_count:,}")
    print(f"  合并组: {len(merge_groups):,}")
    print(f"  最大合并组: {merge_groups[0]['member_count']} 个成员"
          if merge_groups else "  无合并")

    return canonical_map, merge_groups


def _select_canonical(member_ids: List[str], id_to_node: Dict) -> str:
    """从一个聚类中选择最佳的代表 ID（canonical_id）。

    评分策略（各项加权求和，分数最高者当选）：

    1. 类型优先级（主导因素）：
       Company = 100, Beneficial Owner = 50, 其他 = 0
       原因：Company 名称通常最正式/完整，最适合作为对外标识。

    2. 名称信息量（辅助因素）：
       名称长度 × 0.1（截断至 200 字符）
       原因：较长的名称通常包含更多区分性信息
       （如 "Global Seafoods Export & Trading" vs "Global Seafoods"）。

    3. 数据完整性加分：
       有 revenue 数据 +50
       原因：有财务数据的实体通常是更"真实/重要"的记录。

    Returns
    -------
    str 当选为 canonical_id 的原始 ID
    """
    scored = []
    for mid in member_ids:
        node = id_to_node.get(mid, {})
        score = 0

        # ── 类型优先级 ──
        ptype = node.get("primary_type", "")
        if ptype == "Company":
            score += 100
        elif ptype == "Beneficial Owner":
            score += 50
        # Person / Unknown Org 不加分

        # ── 名称长度（信息量代理指标）──
        score += min(len(mid), 200) * 0.1  # 截断防止超长名称主导

        # ── 数据完整性加分 ──
        rev = node.get("revenue_omu")
        if rev and not (isinstance(rev, float) and math.isnan(rev)):
            score += 50

        scored.append((score, mid))

    scored.sort(key=lambda x: -x[0])
    return scored[0][1]


# ══════════════════════════════════════════════════════════════════════
# 5. EDGE LIST UPDATE (边列表更新)
# ══════════════════════════════════════════════════════════════════════

def update_edge_list(
    links: List[Dict],
    canonical_map: Dict[str, str],
) -> Tuple[List[Dict], Dict]:
    """根据实体消歧结果更新边列表。

    边列表更新的三个操作（按顺序）：

    1. ID 重映射：将每条边的 source/target 替换为 canonical_id。
       例如 source="Global Seafoods Ltd" → canonical="Global Seafoods Inc"
       → 现在连接到正确的合并后实体。

    2. 自环移除：合并后 source == target 的边。
       例如 A Ltd 和 A Inc 合并为 A Inc，原来 A Ltd→A Inc 的边变成
       A Inc→A Inc（自环），没有信息价值，移除。

    3. 重复边去重：多条相同 (source, target, type) 的边只保留第一条。
       例如原来有 A Ltd→B 和 A Inc→B 两条同类型边（因为 A 的两个变体
       分别连向 B），合并后变成两条 A Inc→B，只保留一条。

    Returns
    -------
    updated_links : list[dict]
        消歧后的边列表（仅含 source, target, type 三字段）
    stats : dict
        更新统计（原始边数、自环数、重复数、最终边数）
    """
    print(f"\n[边列表更新] 原始边数: {len(links):,}")

    stats = {
        "original_edges": len(links),
        "self_loops_removed": 0,
        "duplicate_edges_removed": 0,
        "final_edges": 0,
    }

    updated = []
    seen_edges = set()        # 用于去重：(source, target, type) 三元组
    self_loop_count = 0
    dup_count = 0

    for lk in links:
        # ── 1) ID 重映射：原始 ID → canonical ID ──
        # 如果 source/target 在 canonical_map 中，替换；否则保留原值
        src = canonical_map.get(lk["source"], lk["source"])
        tgt = canonical_map.get(lk["target"], lk["target"])

        # ── 2) 自环检测 ──
        # 同一个实体的两个变体之间本就不该有边，合并后变成自环
        if src == tgt:
            self_loop_count += 1
            continue

        # ── 3) 重复边检测 ──
        # 以 (source, target, type) 为 key 去重
        edge_key = (src, tgt, lk["type"])
        if edge_key in seen_edges:
            dup_count += 1
            continue
        seen_edges.add(edge_key)

        updated.append({
            "source": src,
            "target": tgt,
            "type": lk["type"],
        })

    stats["self_loops_removed"] = self_loop_count
    stats["duplicate_edges_removed"] = dup_count
    stats["final_edges"] = len(updated)

    print(f"  自环移除: {self_loop_count:,}")
    print(f"  重复边合并: {dup_count:,}")
    print(f"  最终边数: {len(updated):,}")

    return updated, stats


# ══════════════════════════════════════════════════════════════════════
# 6. RESOLVED NODE CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════

def build_resolved_nodes(
    nodes: List[Dict],
    canonical_map: Dict[str, str],
) -> List[Dict]:
    """根据消歧映射构建最终节点列表，聚合被合并实体的属性。

    属性聚合策略（每种属性有独立的合并逻辑）：

    - id: 使用 canonical_id（由 _select_canonical 选出的最佳代表）

    - primary_type: 按优先级取最具体的类型
      优先级：Company(1) > Beneficial Owner(2) > Company Contacts(3) > ...
      例如同一个聚类中既有 Company 又有 Beneficial Owner 成员时，选 Company

    - country: 取第一个（通常是 canonical 自己所属的国家），
      同时保留 all_countries 记录所有出现过的国家以供审计

    - revenue_omu: 取最大值（一个公司的 revenue 数据可能被分散在
      多个变体记录中，取最大值最接近真实经营规模）

    - product_services: 合并去重，用 " | " 连接（保留所有不同描述，
      某些变体可能补充了额外的业务线信息）

    Returns
    -------
    list[dict] 消歧后的节点列表
    """
    print(f"\n[节点重建]")

    # ── 按 canonical ID 分组 ──
    # 将同一聚类的所有原始节点收集到一个 list 中
    canonical_groups = defaultdict(list)
    for n in nodes:
        cid = canonical_map.get(n["id"], n["id"])
        canonical_groups[cid].append(n)

    resolved_nodes = []
    for cid, members in canonical_groups.items():
        all_types = set()
        all_countries = set()
        revenues = []
        products = set()

        for m in members:
            # ── 收集类型 ──
            all_types.add(m.get("primary_type", "Unknown"))
            # ── 收集国家 ──
            c = m.get("country")
            if c:
                all_countries.add(c)
            # ── 收集 revenue（过滤 NaN）──
            rev = m.get("revenue_omu")
            if rev and not (isinstance(rev, float) and math.isnan(rev)):
                revenues.append(rev)
            # ── 收集 product_services ──
            ps = m.get("product_services")
            if ps and ps.strip():
                products.add(ps.strip())

        # ── 主类型：按优先级取最高 ──
        type_priority = {"Company": 1, "Beneficial Owner": 2,
                         "Company Contacts": 3, "Unknown Org": 4, "Person": 5}
        primary_type = min(all_types, key=lambda t: type_priority.get(t, 99))

        # ── Revenue：取最大值 ──
        best_rev = max(revenues) if revenues else float("nan")

        # ── Product Services：合并去重 ──
        best_products = " | ".join(sorted(products)) if products else None

        # ── Country：主国家 + 所有出现过国家 ──
        clean_countries = sorted(c for c in all_countries if c)
        resolved_nodes.append({
            "id": cid,
            "country": clean_countries[0] if clean_countries else None,
            "all_countries": clean_countries,
            "primary_type": primary_type,
            "all_types": sorted(all_types),
            "revenue_omu": best_rev,
            "product_services": best_products,
            "original_record_count": len(members),   # 该实体由多少条记录合并而来
            "is_merged": len(members) > 1,           # 方便下游过滤
        })

    print(f"  解析后实体: {len(resolved_nodes):,} "
          f"(从 {len(nodes):,} 个原始记录)")
    merged_entities = sum(1 for e in resolved_nodes if e["is_merged"])
    print(f"  其中合并实体: {merged_entities:,}")

    return resolved_nodes


# ══════════════════════════════════════════════════════════════════════
# 7. EXPORT
# ══════════════════════════════════════════════════════════════════════

def export_results(
    resolved_nodes: List[Dict],
    updated_links: List[Dict],
    canonical_map: Dict[str, str],
    merge_groups: List[Dict],
    edge_stats: Dict,
    config: Dict,
):
    """导出所有消歧结果，共 5 个输出文件。

    输出文件清单：
    ┌─────────────────────────────────┬──────────┬──────────────────────────────┐
    │ 文件                            │ 格式     │ 用途                         │
    ├─────────────────────────────────┼──────────┼──────────────────────────────┤
    │ resolved_nodes.json             │ JSON     │ 消歧后节点，供下游分析        │
    │ resolved_links.json             │ JSON     │ 消歧后边（去自环+去重）       │
    │ canonical_id_mapping.csv        │ CSV      │ 原始ID→规范ID，供追溯审计     │
    │ resolution_report.json          │ JSON     │ 完整报告含 Top 50 合并组      │
    │ merge_groups.csv                │ CSV      │ 合并组清单，供 Excel 人工审核 │
    └─────────────────────────────────┴──────────┴──────────────────────────────┘
    """
    print("\n" + "=" * 60)
    print("  导出结果")
    print("=" * 60)

    # ── 1) 消歧后的节点 ──
    # 供方向一/二/四的下游分析，取代原始的 clean_nodes.json
    path = OUTPUT_DIR / "resolved_nodes.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(resolved_nodes, f, indent=2, ensure_ascii=False)
    print(f"  resolved_nodes.json ({len(resolved_nodes):,} 实体)")

    # ── 2) 消歧后的边 ──
    # source/target 已映射到 canonical_id，已移除自环和重复边
    path = OUTPUT_DIR / "resolved_links.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(updated_links, f, indent=2, ensure_ascii=False)
    print(f"  resolved_links.json ({len(updated_links):,} 边)")

    # ── 3) ID 映射表（仅包含被重映射的 ID）──
    # CSV 格式方便在 Excel 中筛选和追溯
    path = OUTPUT_DIR / "canonical_id_mapping.csv"
    pd.DataFrame([
        {"original_id": orig, "canonical_id": can}
        for orig, can in sorted(canonical_map.items())
        if orig != can  # 只导出有变化的映射（减少文件大小）
    ]).to_csv(path, index=False, encoding="utf-8-sig")
    changed = sum(1 for o, c in canonical_map.items() if o != c)
    print(f"  canonical_id_mapping.csv ({changed:,} 个 ID 被重映射)")

    # ── 4) 消歧报告（JSON）──
    # 包含配置参数、统计摘要、Top 50 合并组详情
    path = OUTPUT_DIR / "resolution_report.json"
    report = {
        "generated_at": datetime.now().isoformat(),
        "config": config,
        "summary": {
            "original_node_records": config["original_node_count"],
            "resolved_entities": len(resolved_nodes),
            "merged_records": config["original_node_count"] - len(resolved_nodes),
            "merge_groups": len(merge_groups),
            "largest_group_size": merge_groups[0]["member_count"] if merge_groups else 0,
            "edge_stats": edge_stats,
        },
        "top_merge_groups": merge_groups[:50],  # 只保留前 50 避免文件过大
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"  resolution_report.json")

    # ── 5) 合并组 CSV ──
    # 用 " | " 分隔成员名，可直接在 Excel 中打开审核
    path = OUTPUT_DIR / "merge_groups.csv"
    mg_rows = []
    for mg in merge_groups:
        mg_rows.append({
            "canonical_id": mg["canonical_id"],
            "member_count": mg["member_count"],
            "members": " | ".join(mg["members"]),
            "types": ", ".join(t for t in mg["types"] if t),
            "countries": ", ".join(c for c in mg["countries"] if c),
        })
    pd.DataFrame(mg_rows).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  merge_groups.csv")

    print(f"\n  所有输出文件保存在: {OUTPUT_DIR}")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    """主流程：加载 → 标准化 → 检测 → 消歧 → 重建 → 导出。

    流程设计为线性流水线（6 步），每步只依赖前一步的输出：
      1. LOAD         — 从 preprocessing/output/ 加载清洗数据
      2. DEMO         — 展示文本标准化的效果（便于调试阈值）
      3. DETECT       — 模糊匹配 + Union-Find 聚类，发现重复实体
      4. UPDATE_EDGES — 按 canonical 映射修正边、去自环、去重
      5. BUILD_NODES  — 聚合被合并实体的属性到 canonical
      6. EXPORT       — 输出 5 个文件供下游使用
    """
    print("=" * 70)
    print("  方向三：实体消歧与清洗")
    print("  VAST 2023 MC3 — 脏数据修复 & 关联恢复")
    print("=" * 70)

    # ── 1. 加载数据 ──
    nodes, links = load_data()

    # 打印数据概况（了解待消歧的数据面貌）
    type_counts = Counter(n.get("primary_type", "?") for n in nodes)
    print(f"  实体类型分布: {dict(type_counts)}")

    # ── 2. 文本标准化预览 ──
    # 打印几个典型示例，让人直观感受 normalize_entity_name 的效果
    # 如果输出不符合预期（如后缀未剥离干净），可在此阶段调整 COMPANY_SUFFIXES
    print("\n[文本标准化示例]")
    examples = [
        "Global Seafoods Ltd.",
        "Global Seafoods Limited",
        "GLOBAL SEAFOODS, INC.",
        "Smith & Co. LLC",
        "Smith and Company",
        "Atlantic Fishing Corp.",
    ]
    for ex in examples:
        print(f"  '{ex}' → '{normalize_entity_name(ex)}'")

    # ── 3. 重复实体检测（核心步骤）──
    # 分桶 + 两两比对 + Union-Find 聚类
    canonical_map, merge_groups = detect_duplicates(
        nodes, threshold=SIMILARITY_THRESHOLD
    )

    # ── 4. 边列表更新 ──
    # ID 重映射 → 去自环 → 去重边
    updated_links, edge_stats = update_edge_list(links, canonical_map)

    # ── 5. 节点重建 ──
    # 将合并聚类中的属性聚合到 canonical 实体上
    resolved_nodes = build_resolved_nodes(nodes, canonical_map)

    # ── 6. 导出结果 ──
    # 输出 JSON（机器可读）+ CSV（人工可读）
    export_results(
        resolved_nodes, updated_links, canonical_map, merge_groups,
        edge_stats,
        config={
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "same_type_only": SAME_TYPE_ONLY,
            "same_country_only": SAME_COUNTRY_ONLY,
            "original_node_count": len(nodes),
            "original_link_count": len(links),
            "fuzzy_library": "rapidfuzz" if HAS_RAPIDFUZZ else "difflib",
        }
    )

    print("\n" + "=" * 70)
    print("  方向三处理完成！")
    print(f"  输出目录: {OUTPUT_DIR}")
    print(f"  消歧后实体: {len(resolved_nodes):,} (原始: {len(nodes):,})")
    print(f"  消歧后边: {len(updated_links):,} (原始: {len(links):,})")
    print("=" * 70)


if __name__ == "__main__":
    main()
