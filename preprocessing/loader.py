"""
Data loader for CatchNet knowledge graph JSON.
Handles the nested list format where every field is a single-element list.

MC3 原始数据格式特点（为什么需要这个 loader）：
  - JSON 中的每个字段值都被包装在单元素列表中，例如：
    {"id": ["Global Seafoods"], "type": ["Company"], ...}
  - 这是 JSON-LD 或其他语义 Web 格式的常见惯例
  - 本模块将其解包为普通的扁平 dict，方便后续处理

另外：
  - 同一实体名称可能以不同类型多次出现（如 "Jones LLC" 同时作为
    Company 和 Beneficial Owner 出现）→ 后续 resolver.py 合并
  - 有些 link target 是自然人名字而非注册实体 → cleaner.py 创建隐式 Person 节点
"""

import json
from collections import defaultdict


def _unwrap(val):
    """Unpack single-element lists, return None for empty lists.

    处理逻辑：
      - 如果是 list 且有元素 → 返回第一个元素（数据约定每个字段恰好一个值）
      - 如果是 list 但为空 → 返回 None（空值统一处理）
      - 如果不是 list（意外情况） → 原样返回（容错）

    Examples:
      ["Global Seafoods"] → "Global Seafoods"
      [] → None
      None → None
    """
    if isinstance(val, list):
        return val[0] if len(val) > 0 else None
    return val


def load_catchnet(path):
    """Load the CatchNet JSON and normalize to flat dicts.

    核心操作：
      1. 读取原始 JSON
      2. 遍历 nodes 数组，将每个字段从单元素列表解包
      3. 遍历 links 数组，同样解包
      4. 提取元数据（directed, multigraph 标志）

    Returns
    -------
    nodes : list[dict]
        每个节点有 keys:
          - id (str)           : 实体名称
          - type (str)         : Company | Beneficial Owner | Company Contacts
          - country (str)      : 注册国家
          - revenue_omu (float|str|None) : 收入（可能为 "Unknown" 字符串）
          - product_services (str|None)  : 产品/服务描述
    links : list[dict]
        每个边有 keys:
          - source (str)       : 源节点名称
          - target (str)       : 目标节点名称
          - type (str)         : 关系类型
    metadata : dict
        directed (bool), multigraph (bool)
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    nodes = []
    for n in raw.get("nodes", []):
        nodes.append({
            "id": _unwrap(n.get("id", [])),
            "type": _unwrap(n.get("type", [])),
            "country": _unwrap(n.get("country", [])),
            "revenue_omu": _unwrap(n.get("revenue_omu", [])),
            "product_services": _unwrap(n.get("product_services", [])),
        })

    links = []
    for l in raw.get("links", []):
        links.append({
            "source": _unwrap(l.get("source", [])),
            "target": _unwrap(l.get("target", [])),
            "type": _unwrap(l.get("type", [])),
        })

    metadata = {
        "directed": _unwrap(raw.get("directed", [False])),
        "multigraph": _unwrap(raw.get("multigraph", [False])),
    }

    return nodes, links, metadata


def build_node_index(nodes):
    """Build a lookup: node_id -> list of records with that id.

    为什么按 id 分组而非简单 dict?
      同一实体名称可能以不同 type 多次出现（如 Company + Beneficial Owner），
      这些是同一实体的不同角色表述，需要后续合并。
      因此 index 的值是 list[dict] 而非单个 dict。

    使用场景：
      - resolver.py 中按 (name, country) 合并同一实体的多条记录
      - quality.py 中检测 multi-type / multi-country 实体

    Returns
    -------
    dict: id → list[dict]，同一 id 的所有记录
    """
    index = defaultdict(list)
    for n in nodes:
        index[n["id"]].append(n)
    return dict(index)


def build_typed_node_sets(nodes):
    """Return sets of node IDs grouped by their declared type.

    用途：
      - 为 graph_builder 提供类型筛选
      - 为 quality 报告提供类型分布统计
      - 为 cleaner 识别哪些节点是 org（可合并）vs person（不可合并）

    注意：这里的类型是 LOAD 阶段的原始类型。
         经过 RESOLVE 阶段后，类型会被统一为 primary_type。

    Returns
    -------
    companies : set[str]
    beneficial_owners : set[str]
    contacts : set[str]
    """
    companies = set()
    beneficial_owners = set()
    contacts = set()

    for n in nodes:
        t = n["type"]
        if t == "Company":
            companies.add(n["id"])
        elif t == "Beneficial Owner":
            beneficial_owners.add(n["id"])
        elif t == "Company Contacts":
            contacts.add(n["id"])

    return companies, beneficial_owners, contacts
