"""
VAST 2023 MC3 — Unified Shared Configuration
=============================================
所有模块共用的常量定义，消除跨文件重复。
各方向脚本从此处导入，确保阈值、关键词、国家列表一致。

Usage:
    from shared_config import (OFFSHORE_COUNTRIES, SEAFOOD_KEYWORDS,
                               load_config, get_config_path)
"""

from pathlib import Path
from typing import Set, List, Dict, Any

# ══════════════════════════════════════════════════════════════════════
# PROJECT ROOT (auto-detected)
# ══════════════════════════════════════════════════════════════════════
_PROJECT_ROOT = Path(__file__).resolve().parent

# ══════════════════════════════════════════════════════════════════════
# PATH CONSTANTS
# ══════════════════════════════════════════════════════════════════════
DATA_DIR = _PROJECT_ROOT / "MC3"
INPUT_JSON = DATA_DIR / "MC3.json"

PREPROCESSING_OUTPUT = _PROJECT_ROOT / "preprocessing" / "output"
CLEAN_NODES_JSON = PREPROCESSING_OUTPUT / "clean_nodes.json"
CLEAN_LINKS_JSON = PREPROCESSING_OUTPUT / "clean_links.json"

# ══════════════════════════════════════════════════════════════════════
# SEAFOOD-RELATED KEYWORDS (基于 MC3 数据中 product_services 的实际内容)
# ══════════════════════════════════════════════════════════════════════
SEAFOOD_KEYWORDS: List[str] = [
    # ── 基础水产品 ──
    "fish", "seafood", "shellfish", "crustacean", "mollusk",
    # ── 常见经济鱼类 ──
    "tuna", "salmon", "cod", "trout", "mackerel", "sardine",
    "herring", "pollock", "halibut", "haddock", "anchovy",
    "tilapia", "carp", "catfish", "seabass", "pangasius",
    "snapper", "grouper", "barramundi", "whitefish",
    "flatfish", "finfish", "groundfish", "rockfish",
    # ── 甲壳类 / 软体类 ──
    "shrimp", "prawn", "lobster", "crab",
    "squid", "octopus", "cuttlefish",
    "clam", "oyster", "mussel", "scallop", "abalone",
    # ── 加工与产品 ──
    "caviar", "roe", "surimi", "fishmeal", "fish oil", "fish meal",
    "seaweed", "kelp",
    "canned fish", "canned seafood", "frozen fish",
    "fresh fish", "fresh and frozen",
    "fish product", "seafood product",
    "fish processing", "seafood processing",
    # ── 综合水产 ──
    "marine product", "marine food",
    "aquatic product", "aquaculture",
    "sea product", "sea food", "fish and sea",
    "fishing", "fishery", "fisheries",
    # ── 远洋 / 生态捕捞 ──
    "pelagic",
]


# ══════════════════════════════════════════════════════════════════════
# OFFSHORE / TAX-HAVEN / FLAG-OF-CONVENIENCE COUNTRIES
# 来源: VAST 2023 MC3 虚构世界中的避税港和方便旗国家
# ══════════════════════════════════════════════════════════════════════
OFFSHORE_COUNTRIES: Set[str] = {
    "Oceanus", "Marebak", "Isliandor", "Nalakond", "Puerto Sol",
    "Coralmarica", "Utoporiana", "Rio Isla", "Kondanovia", "Sol y Oceana",
    "Mawazam", "Puerto del Mar", "Zawalinda", "Riodelsol", "Faraluna",
    "Arreciviento", "Gavanovia", "Thessalandia", "Vesperanda", "Lumindoria",
    "Merigrad", "Brindisola", "Kethilim", "Solovarossa", "Coralada",
    "Coral Solis", "Talandria", "Brindivaria", "Marifada",
}

# ══════════════════════════════════════════════════════════════════════
# GRAPH CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════
MULTIGRAPH = False
MERGE_DUPLICATE_NODES = True
MIN_COMPONENT_SIZE = 2
MAX_COMPONENTS_FOR_REPORT = 20

# ══════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING — 中心性度量
# ══════════════════════════════════════════════════════════════════════
CENTRALITY_METRICS = [
    "degree", "betweenness", "eigenvector", "pagerank", "closeness",
]

# ══════════════════════════════════════════════════════════════════════
# ENTITY RESOLUTION
# ══════════════════════════════════════════════════════════════════════
SIMILARITY_THRESHOLD = 0.85
SAME_TYPE_ONLY = True
SAME_COUNTRY_ONLY = True

# ══════════════════════════════════════════════════════════════════════
# NODE2VEC EMBEDDING
# ══════════════════════════════════════════════════════════════════════
EMBEDDING_DIM = 64
NUM_WALKS = 10
WALK_LENGTH = 30
NODE2VEC_P = 1.0
NODE2VEC_Q = 0.5
W2V_WINDOW = 10
W2V_EPOCHS = 20
W2V_WORKERS = 4

# ══════════════════════════════════════════════════════════════════════
# OUTPUT FORMATS
# ══════════════════════════════════════════════════════════════════════
EXPORT_CLEAN_JSON = True
EXPORT_NODE_CSV = True
EXPORT_EDGE_CSV = True
EXPORT_FEATURE_CSV = True
EXPORT_COMPONENT_CSV = True
EXPORT_QUALITY_REPORT = True


# ══════════════════════════════════════════════════════════════════════
# HELPER: Compute data-driven thresholds from actual data
# ══════════════════════════════════════════════════════════════════════

def compute_data_driven_thresholds(values: List[float]) -> Dict[str, float]:
    """从实际数据分布计算阈值，替代硬编码的魔法数字。

    返回基于百分位数的阈值字典:
      - p99, p95, p90, p75, p50 (中位数)
      - 用于分层标记的高/中/低阈值
    """
    import numpy as np
    arr = np.array([v for v in values if v is not None and not (
        isinstance(v, float) and v != v  # NaN check
    )])
    if len(arr) == 0:
        return {"p99": 0, "p95": 0, "p90": 0, "p75": 0, "p50": 0}

    return {
        "p99": float(np.percentile(arr, 99)),
        "p95": float(np.percentile(arr, 95)),
        "p90": float(np.percentile(arr, 90)),
        "p75": float(np.percentile(arr, 75)),
        "p50": float(np.percentile(arr, 50)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "count": len(arr),
    }
