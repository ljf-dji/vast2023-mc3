"""
VAST 2023 MC3 — Data Preprocessing Pipeline (Main Entry Point)
=============================================================

组员A (Data Engineer / Algorithm Brain) — Core Deliverable

Pipeline stages:
  1. LOAD      — 解析 JSON，标准化嵌套列表格式
  2. ANALYZE   — 生成数据质量报告（了解数据状况再动手）
  3. CLEAN     — 修正不一致、提取隐式 Person/Unknown Org 节点
  4. RESOLVE   — 按 (名称, 国家) 合并重复实体记录
  5. BUILD     — 构建 NetworkX 图，提取连通分量（商业集团）
  6. FEATURE   — 计算节点级 & 组级特征向量 + 可疑度评分
  7. EXPORT    — 输出清洗数据、特征表、报告给下游

运行方式：
  python -m preprocessing.main
  python preprocessing/main.py

输出目录：preprocessing/output/

流水线的设计原则：
  - 每个阶段只依赖前一个阶段的输出（链式依赖，易于调试）
  - 每个阶段的中间结果可通过独立模块函数调用（方便单元测试）
  - 所有超参数集中在 shared_config.py 和 config.py（方便调参）
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from preprocessing.config import (
    INPUT_JSON, OUTPUT_DIR,
    MIN_COMPONENT_SIZE, MAX_COMPONENTS_FOR_REPORT,
)
from preprocessing.loader import load_catchnet
from preprocessing.quality import analyze, print_report, save_report
from preprocessing.cleaner import (
    clean_nodes, clean_links,
    extract_implicit_nodes, create_person_nodes, create_placeholder_org_nodes,
)
from preprocessing.resolver import resolve_entities, summarize_resolution
from preprocessing.graph_builder import (
    build_graph, extract_components, build_component_table,
)
from preprocessing.features import (
    compute_node_features, compute_group_features,
    build_feature_table,
)
from preprocessing.exporter import export_all


def main():
    print("=" * 70)
    print("  VAST 2023 MC3 — Data Preprocessing Pipeline")
    print("  CatchNet Knowledge Graph -> Clean Data + Features")
    print("=" * 70)

    # ══════════════════════════════════════════════════════════════════
    # Stage 1: LOAD
    # 将嵌套 list 格式的 JSON 解析为扁平的 dict 列表
    # ══════════════════════════════════════════════════════════════════
    print("\n[Stage 1/7] Loading data...")
    nodes, links, metadata = load_catchnet(INPUT_JSON)
    print(f"  Loaded {len(nodes):,} nodes, {len(links):,} links")
    print(f"  directed={metadata['directed']}, multigraph={metadata['multigraph']}")

    # ══════════════════════════════════════════════════════════════════
    # Stage 2: ANALYZE
    # 生成数据质量报告 — 在修复之前先了解问题
    # ══════════════════════════════════════════════════════════════════
    print("\n[Stage 2/7] Analyzing data quality...")
    quality_report = analyze(nodes, links)
    print_report(quality_report)
    save_report(quality_report, OUTPUT_DIR / "data_quality_report.json")

    # ══════════════════════════════════════════════════════════════════
    # Stage 3: CLEAN
    # a) 清洗节点（收入类型转换、产品描述归一化）
    # b) 发现隐式节点（link 中引用的、不在节点目录中的实体）
    # c) 创建 Person 和 Unknown Org 占位节点
    # d) 去重边（移除重复三元组）
    # ══════════════════════════════════════════════════════════════════
    print("\n[Stage 3/7] Cleaning data & extracting implicit nodes...")
    nodes = clean_nodes(nodes)

    # 找出仅出现在 links 中、不在节点目录中的实体
    existing_ids = {n["id"] for n in nodes}
    implicit_sources, implicit_targets = extract_implicit_nodes(links, existing_ids)

    print(f"  Implicit persons (link targets): {len(implicit_targets):,}")
    print(f"  Implicit orgs (link sources): {len(implicit_sources):,}")

    # 为隐式实体创建节点（保证图的完整性，不丢弃任何关系边）
    person_nodes = create_person_nodes(implicit_targets)
    placeholder_orgs = create_placeholder_org_nodes(implicit_sources)

    # 合并：原始节点 + Person 占位节点 + Unknown Org 占位节点
    all_nodes = nodes + person_nodes + placeholder_orgs
    all_node_ids = {n["id"] for n in all_nodes}
    print(f"  Combined node space: {len(all_nodes):,} total")

    # 去重边（以补全后的节点空间为基础）
    links = clean_links(links, all_node_ids)

    # ══════════════════════════════════════════════════════════════════
    # Stage 4: RESOLVE
    # 按 (名称, 国家) 合并重复实体（同名同国 = 同一实体）
    # 合并时会聚合类型、收入、产品描述
    # ══════════════════════════════════════════════════════════════════
    print("\n[Stage 4/7] Resolving entities...")
    resolved_map, entities = resolve_entities(all_nodes)
    summarize_resolution(all_nodes, entities)

    # ══════════════════════════════════════════════════════════════════
    # Stage 5: BUILD
    # 构建 NetworkX 无向图 → 提取连通分量 → 分类每个分量结构
    # ══════════════════════════════════════════════════════════════════
    print("\n[Stage 5/7] Building graph & extracting components...")
    G, entity_lookup = build_graph(entities, links)
    print(f"  Graph: {G.number_of_nodes():,} nodes, "
          f"{G.number_of_edges():,} edges")

    # 提取分量（排除过小的碎片）
    components = extract_components(G)
    print(f"  Connected components (size >= {MIN_COMPONENT_SIZE}): "
          f"{len(components)}")

    if components:
        top_sizes = [c[2] for c in components[:10]]
        print(f"  Top-10 component sizes: {top_sizes}")

    # 构建分量汇总表（带结构分类）
    component_table = build_component_table(
        G, components, top_n=MAX_COMPONENTS_FOR_REPORT
    )

    # ══════════════════════════════════════════════════════════════════
    # Stage 6: FEATURE
    # a) 节点级特征（中心性、领域特征、邻域统计）
    # b) 组级特征（规模、构成、财务、可疑度评分）
    # ══════════════════════════════════════════════════════════════════
    print("\n[Stage 6/7] Computing features...")
    node_features = compute_node_features(G)
    print(f"  Node features: {len(node_features)} nodes")

    # 对每个连通分量计算组级特征
    group_features = []
    for idx, subg, size, comp_nodes in components:
        gf = compute_group_features(subg, node_features)
        if gf:
            gf["component_id"] = idx  # 关联分量 ID
            gf["size"] = size
            group_features.append(gf)

    # 排名 + 添加 rank 列
    group_features = build_feature_table(group_features)
    print(f"  Group features: {len(group_features)} components")

    # 打印 Top 15 最可疑集团（供快速浏览）
    if group_features:
        print("\n  ── Top 15 Most Suspicious Business Groups ──")
        print(f"  {'Rank':<6} {'ID':<8} {'Score':<8} {'Size':<6} "
              f"{'BO-R':<8} {'Off%':<8} {'Seafood':<8} {'Structure':<12}")
        print(f"  {'-'*68}")
        for gf in group_features[:15]:
            # 从 component_table 获取结构类型标签
            comp_id = gf.get("component_id", "?")
            struct = ""
            for ct in component_table:
                if ct.get("component_id") == comp_id:
                    struct = ct.get("structure", "")
                    break

            print(
                f"  {gf['suspiciousness_rank']:<6} "
                f"{str(comp_id):<8} "
                f"{gf['suspiciousness']:<8.4f} "
                f"{gf['node_count']:<6} "
                f"{str(gf.get('bo_ratio','?')):<8} "
                f"{gf.get('offshore_ratio',0):<8.2%} "
                f"{str(gf.get('has_seafood','?')):<8} "
                f"{struct:<12}"
            )

    # ══════════════════════════════════════════════════════════════════
    # Stage 7: EXPORT
    # 输出 6 种数据文件到 preprocessing/output/
    # ══════════════════════════════════════════════════════════════════
    print("\n[Stage 7/7] Exporting outputs...")
    export_all(entities, links, node_features, component_table, group_features)

    # ══════════════════════════════════════════════════════════════════
    # Final Summary — 完整的数据流统计
    # ══════════════════════════════════════════════════════════════════
    catalog_count = len(nodes)
    person_count = len(person_nodes)
    org_count = len(placeholder_orgs)
    entity_count = len(entities)
    g_nodes = G.number_of_nodes()
    g_edges = G.number_of_edges()
    comp_count = len(components)
    feat_count = len(group_features)

    print("=" * 70)
    print("  PIPELINE COMPLETE")
    print(f"  Catalog nodes:      {catalog_count}")
    print(f"  + Implicit persons: {person_count}")
    print(f"  + Implicit orgs:    {org_count}")
    print(f"  Resolved entities:  {entity_count}")
    print(f"  Graph nodes:        {g_nodes}")
    print(f"  Graph edges:        {g_edges}")
    print(f"  Components (>=2):   {comp_count}")
    print(f"  Featured groups:    {feat_count}")
    print(f"  Output: {OUTPUT_DIR}")
    print("=" * 70)

    return {
        "G": G,
        "entities": entities,
        "node_features": node_features,
        "components": components,
        "component_table": component_table,
        "group_features": group_features,
        "quality_report": quality_report,
    }


if __name__ == "__main__":
    results = main()
