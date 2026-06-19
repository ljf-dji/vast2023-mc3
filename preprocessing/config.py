"""
VAST 2023 MC3 — Data Preprocessing Configuration
=================================================
导入 shared_config 中的统一常量，补充 preprocessing 特有的配置。

设计原则：
  - 所有可跨模块共用的阈值、路径、关键词 → shared_config.py
  - preprocessing 特有的算法参数 → 本文件
  - 各方向特有的参数 → 各自脚本顶部
"""

import sys
from pathlib import Path

# 确保可以导入 shared_config（项目根目录在 preprocessing 的上一级）
# sys.path 对子模块 import 是必需的：本文件作为 preprocessing.config 被导入时，
# shared_config 在 PROJECT_ROOT，不在默认 sys.path 中
_PKG_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _PKG_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from shared_config import (  # noqa: E402 — import 必须在 sys.path 调整之后
    DATA_DIR, INPUT_JSON, PREPROCESSING_OUTPUT,
    SEAFOOD_KEYWORDS, OFFSHORE_COUNTRIES,
    MIN_COMPONENT_SIZE, MAX_COMPONENTS_FOR_REPORT,
    CENTRALITY_METRICS,
    MULTIGRAPH, MERGE_DUPLICATE_NODES,
    EXPORT_CLEAN_JSON, EXPORT_NODE_CSV, EXPORT_EDGE_CSV,
    EXPORT_FEATURE_CSV, EXPORT_COMPONENT_CSV, EXPORT_QUALITY_REPORT,
)

# ── Output directory (preprocessing 专属输出) ──────────────────────────
OUTPUT_DIR = _PKG_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Suspicious structure thresholds ────────────────────────────────────
# 这些阈值基于对 MC3 数据中典型异常结构的观察：
#   - 一个公司关联 10+ 受益所有人 (BO) → 高度可疑（正常公司通常 1-3 个）
#   - 一个公司关联 8+ 联系人 → 异常（可能为壳公司联系人网络）
# 注意：这是启发式阈值，features.py 中的 _compute_suspiciousness()
#       使用更细粒度的分段评分，不直接硬编码二值判断
SUSPICIOUS_BO_COUNT = 10
SUSPICIOUS_CONTACT_COUNT = 8
