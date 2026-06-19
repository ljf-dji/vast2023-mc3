"""
Data quality analysis and reporting for CatchNet knowledge graph.

在数据清洗之前先做质量分析，遵循"先了解、再修复"的原则。
质量报告识别五类问题：
  1. 重复节点 — 同一实体多次出现（不同类型/国家）
  2. 混合类型收入 — 有些是数值、有些是 "Unknown" 字符串
  3. 缺失产品描述 — "Unknown" product_services
  4. 悬挂边 — link 的 source/target 不在节点目录中
  5. 重复边 — 相同的 (source, target, type) 出现多次

报告输出：
  - 控制台打印（供开发者快速了解数据状态）
  - JSON 文件保存（供自动化流水线消费）
"""

from collections import Counter, defaultdict
import json
from datetime import datetime


def analyze(nodes, links):
    """Run full QA suite on loaded nodes and links.

    这是一个编排函数（orchestrator）— 调用各个子分析函数，
    收集结果并编译为统一的质量报告。

    Returns
    -------
    dict — 包含 summary, nodes, links, duplicates, issues 五个分区
    """
    report = {
        "generated_at": datetime.now().isoformat(),
        "summary": {},
        "nodes": {},
        "links": {},
        "duplicates": {},
        "issues": [],
    }

    # 执行各维度分析
    _analyze_nodes(nodes, report)
    _analyze_links(nodes, links, report)
    _analyze_duplicates(nodes, report)
    _compile_summary(report)

    return report


def _analyze_nodes(nodes, report):
    """Analyze node-level data quality.

    检测项：
      - 类型分布（Company / BO / Contact 比例是否合理）
      - 国家分布（Top 20 国家，检查是否有预期外的辖区）
      - 收入质量（数值 vs 字符串 vs 缺失）
      - 产品描述质量（存在 vs 缺失 vs "Unknown"）
      - 多类型实体（同一实体承担多个角色）
      - 多国家实体（同名实体出现在多个国家）
    """
    n = len(nodes)

    # ── 基础分布 ──
    type_counts = Counter(nd["type"] for nd in nodes)
    country_counts = Counter(nd["country"] for nd in nodes)

    # ── 收入质量分析 ──
    # 收入质量直接影响后续所有财务相关特征的质量
    rev_numeric = 0
    rev_string = 0
    rev_missing = 0
    rev_string_examples = []  # 保留一些样例，方便开发者查看具体是哪些格式
    for nd in nodes:
        r = nd["revenue_omu"]
        if r is None:
            rev_missing += 1
        elif isinstance(r, (int, float)):
            rev_numeric += 1
        else:
            rev_string += 1
            if len(rev_string_examples) < 10:
                rev_string_examples.append(str(r))

    # ── 产品描述质量分析 ──
    # 产品描述对 seafood_score 计算至关重要
    ps_present = sum(1 for nd in nodes if nd["product_services"])
    ps_missing = n - ps_present
    ps_unknown = sum(1 for nd in nodes if nd["product_services"] == "Unknown")

    # ── 多类型/多国家实体 ──
    # 这些是实体消歧 (resolver.py) 要处理的目标
    id_types = defaultdict(set)
    for nd in nodes:
        id_types[nd["id"]].add(nd["type"])
    multi_type = sum(1 for types in id_types.values() if len(types) > 1)

    # 同名实体在不同国家 → 可能是不同的法律实体，也可能是数据标记错误
    id_countries = defaultdict(set)
    for nd in nodes:
        id_countries[nd["id"]].add(nd["country"])
    multi_country = sum(1 for cs in id_countries.values() if len(cs) > 1)

    report["nodes"] = {
        "total": n,
        "type_distribution": dict(type_counts.most_common()),
        "country_count": len(country_counts),
        "country_top20": dict(country_counts.most_common(20)),
        "revenue_numeric": rev_numeric,
        "revenue_string": rev_string,
        "revenue_missing": rev_missing,
        "revenue_string_examples": rev_string_examples,
        "product_services_present": ps_present,
        "product_services_missing": ps_missing,
        "product_services_unknown": ps_unknown,
        "entity_multi_type": multi_type,
        "entity_multi_country": multi_country,
    }


def _analyze_links(nodes, links, report):
    """Analyze link-level data quality.

    检测项：
      - 边类型分布
      - 悬挂边（source 或 target 不在节点目录中）
      - 重复边组合（相同的 source, target, type 出现多次）
    """
    node_ids = {nd["id"] for nd in nodes}

    type_counts = Counter(lk["type"] for lk in links)

    # 悬挂边检测
    # 这些边无法在图中正确表示（NetworkX 会忽略或报错），
    # 需要在 cleaner.py 中通过创建隐式节点来处理
    missing_source = sum(1 for lk in links if lk["source"] not in node_ids)
    missing_target = sum(1 for lk in links if lk["target"] not in node_ids)

    # 重复边检测
    # 完全相同的 (source, target, type) 出现多次 → cleaner.py 会去重
    combo_counts = Counter()
    for lk in links:
        combo_counts[(lk["source"], lk["target"], lk["type"])] += 1
    duplicate_combos = {k: v for k, v in combo_counts.items() if v > 1}

    report["links"] = {
        "total": len(links),
        "type_distribution": dict(type_counts.most_common()),
        "missing_source_node": missing_source,
        "missing_target_node": missing_target,
        "duplicate_combinations": len(duplicate_combos),
        "duplicate_examples": list(duplicate_combos.keys())[:10],
    }


def _analyze_duplicates(nodes, report):
    """Analyze duplicate entity records in detail.

    重复的定义：同一 id 出现多次（通常伴随不同的 type）。
    例如 "Jones LLC" 出现 3 次：Company, BO, Contact。

    这为 resolver.py 提供预期合并范围的数据依据。
    """
    id_counter = Counter(nd["id"] for nd in nodes)
    dup_ids = {k: v for k, v in id_counter.items() if v > 1}

    # 构建重复样例（前 30 个，按出现次数排序）
    dup_details = []
    for nid, count in sorted(dup_ids.items(), key=lambda x: -x[1])[:30]:
        records = [nd for nd in nodes if nd["id"] == nid]
        types_present = list({r["type"] for r in records})
        countries_present = list({r["country"] for r in records})
        dup_details.append({
            "id": nid,
            "count": count,
            "types": types_present,
            "countries": countries_present,
        })

    report["duplicates"] = {
        "duplicate_id_count": len(dup_ids),
        "total_duplicate_records": sum(dup_ids.values()) - len(dup_ids),
        "top_examples": dup_details,
    }

    # ── 生成问题清单 ──
    # 每个问题包含：严重程度、类别、详情、修复建议

    if dup_ids:
        report["issues"].append({
            "severity": "high",
            "category": "duplicate_nodes",
            "detail": (
                f"{len(dup_ids)} entity names appear multiple times "
                f"({sum(dup_ids.values()) - len(dup_ids)} extra records). "
                f"Many represent the same entity with different roles "
                f"(Company vs BO vs Contact)."
            ),
            "recommendation": "Apply entity resolution: merge same-name records "
                              "that share the same country, treat cross-country "
                              "same-name as potentially distinct entities.",
        })

    if report["nodes"]["revenue_string"] > 0:
        report["issues"].append({
            "severity": "medium",
            "category": "mixed_revenue_types",
            "detail": (
                f"{report['nodes']['revenue_string']} nodes have non-numeric "
                f"revenue (e.g. 'Unknown'). These should be coerced to NaN "
                f"for numeric analysis or imputed."
            ),
            "recommendation": "Coerce 'Unknown' to NaN; consider "
                              "median-by-country imputation.",
        })

    if report["nodes"]["product_services_unknown"] > 0:
        report["issues"].append({
            "severity": "low",
            "category": "unknown_product_services",
            "detail": (
                f"{report['nodes']['product_services_unknown']} nodes have "
                f"'Unknown' product_services. This is likely intentional "
                f"(data providers didn't classify these entities)."
            ),
        })

    if report["links"]["missing_source_node"] > 0 or report["links"]["missing_target_node"] > 0:
        report["issues"].append({
            "severity": "high",
            "category": "dangling_edges",
            "detail": (
                f"{report['links']['missing_source_node']} links reference "
                f"non-existent source nodes; "
                f"{report['links']['missing_target_node']} links reference "
                f"non-existent target nodes."
            ),
            "recommendation": "Remove dangling edges before graph construction.",
        })


def _compile_summary(report):
    """Compile the top-level summary from detailed sections.

    这是报告中最先被阅读的部分 — 用 5 行数字概括数据全貌。
    """
    report["summary"] = {
        "node_count": report["nodes"]["total"],
        "link_count": report["links"]["total"],
        "entity_count_unique": (
            report["nodes"]["total"] - report["duplicates"]["total_duplicate_records"]
        ),
        "duplicate_entities": report["duplicates"]["duplicate_id_count"],
        "issue_count": len(report["issues"]),
        "high_severity": sum(1 for i in report["issues"] if i["severity"] == "high"),
        "medium_severity": sum(1 for i in report["issues"] if i["severity"] == "medium"),
    }


def print_report(report):
    """Pretty-print a quality report to console.

    输出分为四个部分：
      1. Summary — 总览（节点数、边数、问题数）
      2. Nodes   — 节点级质量指标
      3. Links   — 边级质量指标
      4. Issues  — 发现的问题及修复建议
    """
    s = report["summary"]
    print("=" * 70)
    print("  DATA QUALITY REPORT — VAST MC3 CatchNet Knowledge Graph")
    print("=" * 70)
    print(f"\n  Generated: {report['generated_at']}")
    print(f"\n  [Summary]")
    print(f"    Nodes: {s['node_count']:,} (unique: {s['entity_count_unique']:,})")
    print(f"    Links: {s['link_count']:,}")
    print(f"    Duplicate entity names: {s['duplicate_entities']}")
    print(f"    Issues found: {s['issue_count']} "
          f"(high={s['high_severity']}, medium={s['medium_severity']})")

    nd = report["nodes"]
    print(f"\n  [Nodes]")
    print(f"    Types: {nd['type_distribution']}")
    print(f"    Countries: {nd['country_count']}")
    print(f"    Revenue: {nd['revenue_numeric']} numeric, "
          f"{nd['revenue_string']} string, {nd['revenue_missing']} missing")
    print(f"    Product services present: {nd['product_services_present']}, "
          f"Unknown: {nd['product_services_unknown']}")
    print(f"    Multi-type entities: {nd['entity_multi_type']}")
    print(f"    Multi-country entities: {nd['entity_multi_country']}")

    lk = report["links"]
    print(f"\n  [Links]")
    print(f"    Types: {lk['type_distribution']}")
    print(f"    Dangling sources: {lk['missing_source_node']}")
    print(f"    Dangling targets: {lk['missing_target_node']}")
    print(f"    Duplicate combos: {lk['duplicate_combinations']}")

    if report["issues"]:
        print(f"\n  [Issues]")
        for i, iss in enumerate(report["issues"], 1):
            print(f"    #{i} [{iss['severity'].upper()}] {iss['category']}")
            print(f"       {iss['detail'][:120]}...")
            if "recommendation" in iss:
                print(f"       -> {iss['recommendation'][:120]}...")

    print("\n" + "=" * 70)


def save_report(report, path):
    """Write the quality report as JSON.

    default=str 参数处理 datetime 等不可序列化对象。
    """
    out = json.dumps(report, indent=2, ensure_ascii=False, default=str)
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)
