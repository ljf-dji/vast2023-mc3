"""
Export preprocessed data, features, and component summaries for downstream use.

Outputs（文件及目标消费者）:
  - clean_nodes.json / clean_links.json
    → 各方向分析脚本 (方向一〜四) 的输入
  - node_features.csv
    → ML 异常检测、可视化工具（节点级特征）
  - component_summary.csv
    → 可视化工程师 (组员C)，用于交互式图浏览
  - group_features.csv
    → ML 聚类/分类 (组员B)，组级异常检测
  - top_suspicious_groups.json
    → 分析人员 (组员D)，优先调查目标

为什么输出格式同时包含 JSON 和 CSV？
  - JSON: 结构化、支持嵌套、适合程序化消费和 Web 可视化
  - CSV:  扁平化、Excel 可直接打开、适合人工浏览和 Tableau 导入
"""

import json
import csv
import math
from pathlib import Path
from .config import OUTPUT_DIR


def _json_safe(val):
    """Convert non-serializable values for JSON export.

    JSON 标准不支持 NaN、Infinity、-Infinity。
    Python 的 json.dump 默认会序列化这些值为 "NaN" 字符串（非标准行为），
    导致其他 JSON 解析器报错。这里统一转为 None。
    """
    if isinstance(val, float) and math.isnan(val):
        return None
    if isinstance(val, float) and math.isinf(val):
        return None
    return val


def export_clean_nodes(entities, path=None):
    """Export resolved entities as clean JSON.

    输出字段的子集（与原始格式相比更简洁）：
      id, country, primary_type, roles, revenue_omu, product_services
    去掉了 _raw_revenue、record_count 等预处理专用的内部字段。
    """
    path = path or OUTPUT_DIR / "clean_nodes.json"
    out = []
    for e in entities:
        out.append({
            "id": e["id"],
            "country": e["country"],
            "primary_type": e["primary_type"],
            "roles": e["roles"],
            "revenue_omu": _json_safe(e["revenue_omu"]),
            "product_services": e["product_services"],
        })
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"  Exported: {path} ({len(out)} entities)")


def export_clean_links(links, path=None):
    """Export cleaned links as JSON.

    边已去重（cleaner.py），格式与输入一致：source, target, type。
    """
    path = path or OUTPUT_DIR / "clean_links.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(links, f, indent=2, ensure_ascii=False)
    print(f"  Exported: {path} ({len(links)} links)")


def export_node_features_csv(node_features, path=None):
    """Export per-node feature vectors as CSV for ML.

    输出字段包括所有中心性度量、领域特征和邻域统计。
    roles 列（list 类型）被 "|".join 序列化为字符串，因为 CSV 不支持嵌套结构。
    """
    path = path or OUTPUT_DIR / "node_features.csv"
    if not node_features:
        return

    # 从第一个样本推断列名（所有节点的特征结构一致）
    sample = next(iter(node_features.values()))
    fieldnames = list(sample.keys())

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for nf in node_features.values():
            row = {}
            for k in fieldnames:
                v = nf.get(k)
                # list → "|" 分隔的字符串（与方向二的处理一致）
                if isinstance(v, list):
                    v = "|".join(str(x) for x in v)
                row[k] = v
            writer.writerow(row)
    print(f"  Exported: {path} ({len(node_features)} rows)")


def export_component_summary(component_table, path=None):
    """Export connected component summaries as CSV.

    嵌套字段（type_distribution, edge_type_distribution）被展开为 JSON 字符串。
    top_nodes 和 countries 被 "|".join 为字符串。
    """
    path = path or OUTPUT_DIR / "component_summary.csv"
    if not component_table:
        return

    # 展平嵌套字段
    rows = []
    for comp in component_table:
        row = {}
        for k, v in comp.items():
            if isinstance(v, list):
                row[k] = "|".join(str(x) for x in v)
            elif isinstance(v, dict):
                # dict 类型 → JSON 字符串（方便下游解析）
                row[k] = json.dumps(v, ensure_ascii=False)
            else:
                row[k] = v
        rows.append(row)

    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Exported: {path} ({len(rows)} components)")


def export_group_features(group_features, path=None):
    """Export group-level features for ML clustering/classification.

    这是组级异常检测的主要输入。每行是一个商业集团的全套特征。
    NaN 值被替换为空字符串以兼容 CSV 格式（Excel 会正确显示为空单元格）。
    """
    path = path or OUTPUT_DIR / "group_features.csv"
    if not group_features:
        return

    fieldnames = list(group_features[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for gf in group_features:
            row = {}
            for k in fieldnames:
                v = gf.get(k)
                if isinstance(v, float) and math.isnan(v):
                    v = ""  # NaN → 空单元格
                row[k] = v
            writer.writerow(row)
    print(f"  Exported: {path} ({len(group_features)} groups)")


def export_top_suspicious(group_features, component_table, top_n=50, path=None):
    """Export the top-N most suspicious groups as JSON for investigator use.

    从 component_table 中匹配结构类型信息，丰富输出内容：
      - structure: star / hub_spoke / clique / chain / ...
      - top_nodes: 前 5 个节点名称（方便调查人员快速定位）
      - countries: 涉及的管辖区列表

    这是调查人员的"优先目标清单"——排最前面的就是最值得关注的集团。

    Parameters
    ----------
    group_features : list[dict] — 来自 build_feature_table() 的排序结果
    component_table : list[dict] — 来自 build_component_table()
    top_n : int — 输出前 N 个最可疑集团
    path : Path or None — 输出路径
    """
    path = path or OUTPUT_DIR / "top_suspicious_groups.json"

    # 构建 component_id → 结构信息 的查找表
    struct_lookup = {}
    for ct in component_table:
        cid = ct.get("component_id")
        if cid is not None:
            struct_lookup[cid] = {
                "structure": ct.get("structure", "unknown"),
                "top_nodes": ct.get("top_nodes", [])[:5],
                "countries": ct.get("countries", []),
            }

    # 按 suspiciousness 降序取 top N
    ranked = sorted(
        group_features,
        key=lambda x: -x.get("suspiciousness", 0)
    )[:top_n]

    out = []
    for i, gf in enumerate(ranked):
        comp_id = gf.get("component_id")
        struct_info = struct_lookup.get(comp_id, {})
        out.append({
            "rank": i + 1,
            "component_id": comp_id,
            "suspiciousness": gf.get("suspiciousness"),
            "node_count": gf.get("node_count"),
            "edge_count": gf.get("edge_count"),
            "company_count": gf.get("company_count"),
            "bo_count": gf.get("bo_count"),
            "density": gf.get("density"),
            "bo_ratio": gf.get("bo_ratio"),
            "country_count": gf.get("country_count"),
            "offshore_ratio": gf.get("offshore_ratio"),
            "has_seafood": gf.get("has_seafood"),
            "revenue_total": _json_safe(gf.get("revenue_total")),
            "structure": struct_info.get("structure", "unknown"),
            "sample_nodes": struct_info.get("top_nodes", []),
            "countries": struct_info.get("countries", []),
        })

    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"  Exported: {path} ({len(out)} top suspicious groups)")


def export_all(entities, links, node_features, component_table, group_features):
    """Run all exports — 一次性输出所有 6 种文件。

    调用顺序：
      clean_nodes.json → clean_links.json → node_features.csv →
      component_summary.csv → group_features.csv → top_suspicious_groups.json
    """
    print("\n[Exporting preprocessed data]")
    export_clean_nodes(entities)
    export_clean_links(links)
    export_node_features_csv(node_features)
    export_component_summary(component_table)
    export_group_features(group_features)
    export_top_suspicious(group_features, component_table)
    print("  All exports complete.\n")
