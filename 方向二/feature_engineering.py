"""
方向二：基于实体属性扁平化与特征工程的预处理（侧重相似度度量与聚类）
====================================================================

设计意图：
  将异质图的关联关系和属性特征聚合到"公司"这一单一实体维度，
  构建结构化的高维特征向量，为后续的相似性分组（聚类）和
  降维（如 UMAP/t-SNE）做准备。

核心功能：
  1. 缺失值与离群值处理（中位数填充 + 缺失标记列）
  2. 数值特征对数变换（减小极值影响，基于实际偏度自动选择列）
  3. 关系特征聚合（所有者数、雇员数、产品种类等）
  4. 分类特征独热编码（国家、主营业务）
  5. 连续型特征分位数映射（QuantileTransformer 应对极端偏态）
  6. 输出可直接用于聚类的特征矩阵

输入：preprocessing/output/clean_nodes.json + clean_links.json
输出：方向二/output/feature_matrix.csv + feature_descriptions.json + all_nodes_features.csv

设计哲学：
  "让数据自己说话" — 阈值从数据分位数推导，列从偏度自动选择，
  不硬编码任何特定公司名称或国家。
"""

import json
import math
import sys
from pathlib import Path
from collections import Counter
from datetime import datetime
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

# ── Paths (dynamically computed) ─────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT))
from shared_config import (  # noqa: E402 — import 须在 sys.path 调整之后
    CLEAN_NODES_JSON, CLEAN_LINKS_JSON,
    SEAFOOD_KEYWORDS, OFFSHORE_COUNTRIES,
    compute_data_driven_thresholds,
)

CLEAN_NODES = CLEAN_NODES_JSON
CLEAN_LINKS = CLEAN_LINKS_JSON

# ── Feature engineering config ───────────────────────────────────────
# 独热编码最大类别数：
#   超过此阈值的低频率类别合并为 "OTHER"。
#   为什么是 30？经验规则：One-Hot 编码超过 30 列时，
#   后续 ML 模型的维度灾难风险显著上升，且信息增益递减。
MAX_ONEHOT_CATEGORIES = 30


# ══════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ══════════════════════════════════════════════════════════════════════

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """加载清洗后的节点和边数据。

    JSON → pandas DataFrame 的转换：
      节点表用 id 做主键，边表有 source, target, type 三列。
      pandas 的选择是为了后续的 groupby/merge/apply 操作链。

    Returns
    -------
    nodes_df : pd.DataFrame — id, country, primary_type, roles,
                              revenue_omu, product_services
    links_df : pd.DataFrame — source, target, type
    """
    with open(CLEAN_NODES, "r", encoding="utf-8") as f:
        nodes_raw = json.load(f)
    with open(CLEAN_LINKS, "r", encoding="utf-8") as f:
        links_raw = json.load(f)

    nodes_df = pd.DataFrame(nodes_raw)
    links_df = pd.DataFrame(links_raw)

    print(f"[加载] 节点: {len(nodes_df):,}, 边: {len(links_df):,}")
    return nodes_df, links_df


# ══════════════════════════════════════════════════════════════════════
# 2. MISSING VALUE & OUTLIER HANDLING
# ══════════════════════════════════════════════════════════════════════

def _safe_isna(series: pd.Series) -> pd.Series:
    """安全检测缺失值 (兼容混合类型列)。

    问题：当 Series 中有 str 和 float 混存时，pd.isna() 对字符串 "nan"
         不会识别为缺失（它只识别 np.nan / None / NaT）。
         但我们的数据中 "nan" 字符串表示"无数据"。
         因此额外检查：将值转为小写字符串后比对 "nan"。
    """
    return series.isna() | (series.astype(str).str.lower() == "nan")


def handle_missing_and_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """处理缺失值与离群值。

    策略（"标记而非删除"原则）：
    - 缺失值：中位数填充 + 添加缺失标记列（保留"最初缺失"的信息）
    - 离群值：IQR 方法标记（不裁剪 — 离群值本身可能是重要信号）
    - 所有阈值数据驱动，不硬编码具体数值

    为什么"标记而非删除"？
      缺失值本身可能是异常信号。例如一个公司的 revenue 缺失，
      可能意味着它故意不披露财务信息（壳公司的典型特征）。
      添加 _missing 标记列让 ML 模型可以利用这个信号。
    """
    df = df.copy()
    print("\n[缺失值处理]")

    rev_col = "revenue_omu"
    if rev_col in df.columns:
        # ── 强制转换为数值 ──
        # pd.to_numeric(..., errors='coerce') 将 "Unknown" 等非数值字符串转为 NaN
        original = df[rev_col].copy()
        df[rev_col] = pd.to_numeric(df[rev_col], errors="coerce")
        df["revenue_missing"] = df[rev_col].isna()
        missing_count = df["revenue_missing"].sum()
        print(f"  revenue_omu 缺失: {missing_count:,} / {len(df):,} "
              f"({missing_count / len(df) * 100:.1f}%)")

        # ── 中位数填充 ──
        # 中位数比均值更鲁棒，不受极端值影响
        # 如果中位数也是 NaN（全部缺失）→ 回退到 0
        median_val = df[rev_col].median()
        if pd.isna(median_val):
            median_val = 0.0
        df[rev_col] = df[rev_col].fillna(median_val)
        print(f"  中位数填充值: {median_val:,.0f}")

        # ── IQR 离群值标记（3×IQR 宽松阈值）──
        # 使用 3×IQR 而非 1.5×IQR：标记极端离群值，而非一般波动
        Q1 = df[rev_col].quantile(0.25)
        Q3 = df[rev_col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 3.0 * IQR
        upper = Q3 + 3.0 * IQR
        df["revenue_outlier"] = (df[rev_col] < lower) | (df[rev_col] > upper)
        outlier_pct = df["revenue_outlier"].sum() / len(df) * 100
        print(f"  revenue 离群值 (3×IQR, 上下界=[{lower:,.0f}, {upper:,.0f}]): "
              f"{df['revenue_outlier'].sum():,} ({outlier_pct:.1f}%)")

    # product_services 缺失
    if "product_services" in df.columns:
        df["products_missing"] = df["product_services"].isna() | (
            df["product_services"].astype(str).str.strip() == ""
        )
        print(f"  product_services 缺失: {df['products_missing'].sum():,}")

    # country 缺失
    if "country" in df.columns:
        df["country_missing"] = df["country"].isna() | (
            df["country"].astype(str).str.strip() == ""
        )
        print(f"  country 缺失: {df['country_missing'].sum():,}")

    return df


# ══════════════════════════════════════════════════════════════════════
# 3. LOG TRANSFORMATION (数据驱动：自动检测偏态列)
# ══════════════════════════════════════════════════════════════════════

def apply_log_transform(df: pd.DataFrame) -> pd.DataFrame:
    """对高度偏态分布的数值列自动进行 log(1+x) 变换。

    为什么需要对数变换？
      收入、网络规模等变量通常呈幂律分布（少数大值 + 大量小值）。
      这种分布的偏度 >> 1，会严重影响基于距离的算法（K-Means、DBSCAN）。
      log(1+x) 变换缓解了偏态，使分布更接近正态。

    自动检测规则：
      - 偏度绝对值 > 2.0 → 高度偏态 → 自动变换
      - 偏度 ≤ 2.0 → 跳过（不需要变换或变换无效）
      - 二值列（unique ≤ 2）→ 跳过（变换无意义）
      - 已有的 _log 列、_missing 标记、_outlier 标记 → 跳过

    如果列中有负数：使用 offset = |min| + 1 使所有值为正后再 log。
    """
    df = df.copy()
    print("\n[对数变换]")

    # 只处理数值列
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        # 跳过已处理过的列
        if col.endswith("_log") or col.endswith("_missing") or col.endswith("_outlier"):
            continue
        # 跳过二值列（log transform 对它无效）
        unique_vals = df[col].dropna().unique()
        if len(unique_vals) <= 2:
            continue

        # 计算偏度（Fisher-Pearson 标准化矩系数）
        skew = df[col].skew()
        if abs(skew) > 2.0:
            # 处理负数：offset = |min| + 1，确保所有值 > 0
            min_val = df[col].min()
            offset = abs(min_val) + 1 if min_val < 0 else 0
            log_col = f"{col}_log"
            # log1p(x) = log(1+x)，在 x=0 附近数值更稳定
            df[log_col] = np.log1p(df[col] + offset)
            skew_after = df[log_col].skew()
            print(f"  {col}: 偏度 {skew:.2f} → {skew_after:.2f} "
                  f"(自动检测, offset={offset})")
        else:
            print(f"  {col}: 偏度 {skew:.2f} (跳过, |skew| ≤ 2.0)")

    return df


# ══════════════════════════════════════════════════════════════════════
# 4. RELATIONAL FEATURE AGGREGATION
# ══════════════════════════════════════════════════════════════════════

def aggregate_relational_features(
    nodes_df: pd.DataFrame, links_df: pd.DataFrame
) -> pd.DataFrame:
    """从边列表中聚合每个节点的邻域关系特征。

    将图关系"压平"到节点表中：
      - 入边（作为 target）：被多少实体指向
      - 出边（作为 source）：指向多少实体
      - BO 关系数：关联的受益所有人数量
      - Contact 关系数：关联的联系人数量

    为什么分别统计 BO 和 Contact？
      BO→Company 表示所有权/控制关系（核心信号）
      Contact→Company 表示管理/代表关系（辅助信号）
      两者在异常检测中权重不同 — BO 关系多比 Contact 关系多更可疑。
    """
    df = nodes_df.copy()
    print("\n[关系特征聚合]")

    # 边类型分布（帮助理解数据构成）
    edge_types = links_df["type"].value_counts().to_dict()
    print(f"  边类型分布: {edge_types}")

    # 入边统计（节点作为 target — 被指向）
    # groupby target → 计算每个 target 的入边数、BO 数、Contact 数
    in_edges = links_df.groupby("target").agg(
        in_edge_count=("source", "count"),
        # 使用 lambda 在 groupby 内部计数特定类型（比事后 pivot 更高效）
        in_bo_count=("type", lambda x: (x == "Beneficial Owner").sum()),
        in_contact_count=("type", lambda x: (x == "Company Contacts").sum()),
    ).reset_index().rename(columns={"target": "node_id"})

    # 出边统计（节点作为 source — 指向别人）
    out_edges = links_df.groupby("source").agg(
        out_edge_count=("target", "count"),
    ).reset_index().rename(columns={"source": "node_id"})

    # ── 合并到节点表 ──
    # left join: 没有边的节点入/出边计数为 0
    df = df.merge(in_edges, left_on="id", right_on="node_id", how="left")
    df = df.merge(out_edges, left_on="id", right_on="node_id", how="left")

    # 填充缺失值为 0（没有对应关系 = 0 条边）
    for col in ["in_edge_count", "in_bo_count", "in_contact_count", "out_edge_count"]:
        df[col] = df[col].fillna(0).astype(int)

    # 总关系数 = 入边 + 出边
    df["total_relationship_count"] = df["in_edge_count"] + df["out_edge_count"]

    # 清理 merge 产生的临时列
    df = df.drop(columns=["node_id_x", "node_id_y"], errors="ignore")

    print(f"  入边: mean={df['in_edge_count'].mean():.1f}, "
          f"max={df['in_edge_count'].max()}")
    print(f"  出边: mean={df['out_edge_count'].mean():.1f}, "
          f"max={df['out_edge_count'].max()}")

    return df


# ══════════════════════════════════════════════════════════════════════
# 5. DOMAIN FEATURES (使用统一配置)
# ══════════════════════════════════════════════════════════════════════

def _calc_seafood_score(products) -> float:
    """计算海产品相关性评分 (0.0 ~ 1.0)。

    使用 shared_config 中的 SEAFOOD_KEYWORDS 列表。
    归一化逻辑与 preprocessing/features.py 的 _compute_seafood_score 一致：
      每命中 1 个关键词 → 1/3 分，最多 1.0 分。
    """
    if not products or not isinstance(products, str):
        return 0.0
    text = products.lower()
    hits = sum(1 for kw in SEAFOOD_KEYWORDS if kw in text)
    return min(hits / 3.0, 1.0)


def compute_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """计算业务领域相关特征。

    四项领域特征：
      1. seafood_score: 海产品相关性（从 shared_config 关键词计算）
      2. is_offshore: 是否在避税港/方便旗国家注册
      3. 类型标记: is_company, is_beneficial_owner, is_person
      4. 多角色标记: is_multi_role（同一实体承担多个角色）

    这些特征提供领域知识信号，与纯粹的图拓扑特征互补。
    """
    df = df.copy()
    print("\n[领域特征]")

    # 海产品相关性
    df["seafood_score"] = df["product_services"].apply(_calc_seafood_score)
    seafood_count = (df["seafood_score"] > 0).sum()
    print(f"  海产品相关: {seafood_count:,} ({seafood_count / len(df) * 100:.1f}%)")

    # 离岸标记（使用 shared_config 中维护的 OFFSHORE_COUNTRIES 集合）
    df["is_offshore"] = df["country"].apply(
        lambda c: c in OFFSHORE_COUNTRIES if isinstance(c, str) else False
    )
    offshore_count = df["is_offshore"].sum()
    print(f"  离岸实体: {offshore_count:,} ({offshore_count / len(df) * 100:.1f}%)")

    # 类型标记（为下游分类器提供明确的二值特征）
    df["is_company"] = df["primary_type"] == "Company"
    df["is_beneficial_owner"] = df["primary_type"] == "Beneficial Owner"
    df["is_person"] = df["primary_type"] == "Person"
    print(f"  Company: {df['is_company'].sum():,}, "
          f"BO: {df['is_beneficial_owner'].sum():,}, "
          f"Person: {df['is_person'].sum():,}")

    # 多角色：同一实体同时以多种身份出现（如 Company + BO）
    if "roles" in df.columns:
        df["multi_role_count"] = df["roles"].apply(
            lambda r: len(r) if isinstance(r, list) else 1
        )
        df["is_multi_role"] = df["multi_role_count"] > 1
        print(f"  多角色: {df['is_multi_role'].sum():,}")

    # 有收入数据标记
    df["has_revenue"] = ~(df.get("revenue_missing", pd.Series(True, index=df.index)))
    return df


# ══════════════════════════════════════════════════════════════════════
# 6. ONE-HOT ENCODING
# ══════════════════════════════════════════════════════════════════════

CATEGORICAL_COLS = ["country", "primary_type"]


def apply_onehot_encoding(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """对分类特征进行独热编码。

    策略：
      - 类别数 ≤ MAX_ONEHOT_CATEGORIES → 全量编码
      - 类别数 > MAX_ONEHOT_CATEGORIES → Top-(N-1) + "OTHER" 桶
        只保留高频类别，其余合并为 OTHER
      - 缺失值先填充 "UNKNOWN" 再编码（不丢弃任何行）

    为什么对 country 做 One-Hot？
      国家不是一个连续变量，也不是一个有序变量。
      不同国家之间没有数学上的大小关系，所以需要二值化。
      One-Hot 编码后的 country 列可以让 ML 模型针对性学习
      每个国家的异常模式权重。

    Returns
    -------
    df : pd.DataFrame — 添加了 One-Hot 列
    encoding_info : dict — 编码元信息（哪些列、保留了多少类别等）
    """
    df = df.copy()
    encoding_info = {}
    print("\n[独热编码]")

    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue

        # 缺失值填充
        df[col] = df[col].fillna("UNKNOWN")
        value_counts = df[col].value_counts()
        n_unique = len(value_counts)
        print(f"  {col}: {n_unique} 个不同值")

        if n_unique > MAX_ONEHOT_CATEGORIES:
            # ── 高频保留 + OTHER ──
            # 例如 country 有 200+ 个国家，只保留前 29 个 + "OTHER"
            top_cats = value_counts.head(MAX_ONEHOT_CATEGORIES - 1).index.tolist()
            encoded = df[col].apply(lambda x: x if x in top_cats else "OTHER")
            dummies = pd.get_dummies(encoded, prefix=col)
            df = pd.concat([df, dummies.astype(int)], axis=1)
            encoding_info[col] = {
                "method": "onehot_top_n",
                "n_original": n_unique,
                "n_kept": len(top_cats) + 1,
                "top_categories": top_cats,
            }
            print(f"    → 保留前 {len(top_cats)} + OTHER, "
                  f"{dummies.shape[1]} 个二值列")
        else:
            # ── 全量编码 ──
            dummies = pd.get_dummies(df[col], prefix=col)
            df = pd.concat([df, dummies.astype(int)], axis=1)
            encoding_info[col] = {
                "method": "onehot",
                "n_categories": n_unique,
                "categories": value_counts.index.tolist(),
            }
            print(f"    → {dummies.shape[1]} 个二值列")

    return df, encoding_info


# ══════════════════════════════════════════════════════════════════════
# 7. SCALING & FEATURE MATRIX
# ══════════════════════════════════════════════════════════════════════

def build_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], Dict]:
    """构建标准化特征矩阵 (仅 Company 实体)。

    步骤:
    1. 选择数值 + 布尔 + One-Hot 列作为候选特征
    2. 排除标识符（id）和原始文本列（product_services）
    3. 区分连续列（需映射）和二值列（不处理）
    4. QuantileTransformer 将连续列强制映射为正态分布，平滑长尾
    5. 仅保留 Company 类型的行

    为什么只保留 Company？
      下游的聚类和降维目标是"哪些公司最相似/最异常"。
      Person 和 BO 节点作为特征已被聚合到公司的关系特征中
      （如 in_bo_count），不需要单独分析。

    二值列为什么不标准化？
      任何缩放器对二值列 (0/1) 的结果仍然是 0/1 的缩放版本，
      没有额外信息增益，反而稀释了原始 0/1 的可解释性。
    """
    df = df.copy()
    print("\n[特征矩阵构建]")

    # ── 排除非特征列 ──
    exclude_patterns = ["id", "_raw", "product_services", "node_id"]
    exclude_cols = {"roles"}  # roles 是 list 类型，不适合做 ML 特征
    for col in df.columns:
        for pat in exclude_patterns:
            if pat in col:
                exclude_cols.add(col)

    candidate_cols = [c for c in df.columns if c not in exclude_cols]
    print(f"  候选列: {len(candidate_cols)}, 排除: {len(exclude_cols)}")

    # ── 分类：数值列 vs 其他 ──
    numeric_cols = []
    for col in candidate_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        elif df[col].dtype == bool:
            numeric_cols.append(col)  # bool 也算数值（0/1）

    # ── 进一步细分：连续列 vs 二值列 ──
    bool_cols = []
    scale_cols = []
    for col in numeric_cols:
        unique_vals = df[col].dropna().unique()
        if len(unique_vals) <= 2:
            bool_cols.append(col)   # 0/1 列 → 不需要缩放
        else:
            scale_cols.append(col)  # 连续值 → 需要平滑分布

    # 二值列转为 int 类型（确保 0/1 干净）
    for col in bool_cols:
        df[col] = df[col].fillna(0).astype(int)

    print(f"  连续/映射列: {len(scale_cols)}, 二值/布尔列: {len(bool_cols)}")

    # ── QuantileTransformer (处理极端长尾分布) ──
    if scale_cols:
        # 使用 QuantileTransformer 将长尾分布强制映射为正态分布
        scaler = QuantileTransformer(output_distribution='normal', random_state=42)
        
        # 填充残留 NaN 为 0（已在 handle_missing 阶段处理，但防御式编程）
        df_scale = df[scale_cols].fillna(0)
        scaled_values = scaler.fit_transform(df_scale)
        
        df_scaled = pd.DataFrame(scaled_values, columns=scale_cols, index=df.index)
        for col in scale_cols:
            df[col] = df_scaled[col]
        print(f"  QuantileTransformer 完成 (已将极端偏态映射为平滑正态分布)")

    # ── 仅保留 Company 实体 ──
    company_mask = df.get("is_company", pd.Series(False, index=df.index)).astype(bool)
    if company_mask.sum() == 0:
        print("  [警告] 没有 Company 类型实体，使用全部节点")
        company_mask = pd.Series(True, index=df.index)

    company_df = df[company_mask].copy()

    # 最终特征列列表（排除 id 和临时列）
    feature_columns = [c for c in numeric_cols if c in df.columns]
    feature_columns = [c for c in feature_columns
                       if c not in ("id", "node_id") and "node_id" not in c]

    # 构建特征矩阵：index=id, columns=特征
    feature_matrix = company_df[["id"] + feature_columns].set_index("id")

    print(f"  最终特征矩阵: {feature_matrix.shape[0]:,} 行 × "
          f"{feature_matrix.shape[1]} 列")

    # ── 数据分布摘要（前 5 个特征的分位数统计）──
    print("\n  ── 数据分布摘要 ──")
    for col in feature_matrix.columns[:5]:
        try:
            vals = feature_matrix[col].dropna()
            if len(vals) > 0:
                p50 = vals.quantile(0.5)
                p95 = vals.quantile(0.95)
                print(f"  {col}: median={p50:.3f}, p95={p95:.3f}, "
                      f"range=[{vals.min():.3f}, {vals.max():.3f}]")
        except Exception:
            pass

    # 元数据（提供给下游使用方了解特征含义）
    feature_meta = {
        "n_samples": int(feature_matrix.shape[0]),
        "n_features": int(feature_matrix.shape[1]),
        "n_scaled": len(scale_cols),       # 经过 QuantileTransformer 的列数
        "n_binary": len(bool_cols),        # 二值列数
        "scaled_columns": [str(c) for c in scale_cols],
        "binary_columns": [str(c) for c in bool_cols],
        "all_columns": [str(c) for c in feature_columns],
    }

    return feature_matrix, feature_columns, feature_meta


# ══════════════════════════════════════════════════════════════════════
# 8. EXPORT
# ══════════════════════════════════════════════════════════════════════

def export_results(
    feature_matrix: pd.DataFrame,
    feature_meta: Dict,
    encoding_info: Dict,
    all_nodes_df: pd.DataFrame,
):
    """导出结果到 output/ 目录。

    3 个输出文件：
      1. feature_matrix.csv
         → 仅 Company 实体 + 映射后数值特征 + 二值特征
         → 可直接输入 K-Means, DBSCAN, UMAP, t-SNE
      2. feature_descriptions.json
         → 每个特征列的业务含义说明 + 编码/分布映射元信息
         → 方便后续解释 ML 结果（如"DBSCAN 把高 in_bo_count 公司聚为一类"）
      3. all_nodes_features.csv
         → 所有实体的特征（Company + BO + Person + Contact）
         → 用于更广的分析角度
    """
    print("\n" + "=" * 60)
    print("  导出结果")
    print("=" * 60)

    # 1) 特征矩阵（核心输出 — 可直接喂给 scikit-learn）
    path = OUTPUT_DIR / "feature_matrix.csv"
    feature_matrix.to_csv(path, encoding="utf-8-sig")
    print(f"  ✓ feature_matrix.csv ({feature_matrix.shape[0]:,} × "
          f"{feature_matrix.shape[1]})")

    # 2) 特征描述（元数据 — 解释每列的业务含义）
    path = OUTPUT_DIR / "feature_descriptions.json"
    descriptions = {
        "generated_at": datetime.now().isoformat(),
        "meta": feature_meta,
        "encoding_info": encoding_info,
        "column_descriptions": {
            "revenue_omu": "年收入（已做中位数填充，单位：OMU）",
            "revenue_omu_log": "年收入对数变换 log(1+x)，用于降偏态",
            "revenue_missing": "收入缺失标记（1=收入原始数据缺失）",
            "revenue_outlier": "收入离群值标记（3×IQR 阈值）",
            "products_missing": "产品描述缺失标记",
            "country_missing": "国家缺失标记",
            "in_edge_count": "入边总数（指向此节点的边数）",
            "in_bo_count": "受益所有人数量（指向此节点的 BO 边数）",
            "in_contact_count": "公司联系人数量",
            "out_edge_count": "出边总数（此节点指出的边数）",
            "total_relationship_count": "总关系数（入边 + 出边）",
            "seafood_score": "海产品相关性评分（0.0~1.0，命中关键词比例）",
            "is_offshore": "离岸/避税港标记（1=在 OFFSHORE_COUNTRIES 中）",
            "is_company": "公司类型标记",
            "is_beneficial_owner": "受益所有人标记",
            "is_person": "个人标记",
            "is_multi_role": "多角色标记（同一实体承担多个角色）",
            "multi_role_count": "角色数量",
            "has_revenue": "有收入数据标记",
            # One-Hot 编码列的业务含义
            "country_*": "国家 One-Hot 编码（各列表示实体是否在该国）",
            "primary_type_*": "类型 One-Hot 编码（各列表示实体的主类型）",
        },
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(descriptions, f, indent=2, ensure_ascii=False)
    print(f"  ✓ feature_descriptions.json")

    # 3) 全节点特征表（包括非 Company 实体）
    path = OUTPUT_DIR / "all_nodes_features.csv"
    all_nodes_df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  ✓ all_nodes_features.csv ({len(all_nodes_df):,} 行)")

    print(f"\n  输出目录: {OUTPUT_DIR}")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  方向二：实体属性扁平化与特征工程")
    print("  VAST 2023 MC3 — 相似度度量与聚类预处理")
    print("=" * 70)

    # 输入文件存在性验证
    if not CLEAN_NODES.exists():
        print(f"[错误] 输入文件不存在: {CLEAN_NODES}")
        print("  请先运行 preprocessing/main.py 生成中间数据")
        sys.exit(1)

    # 1. 加载 → 2. 缺失值/离群值 → 3. 对数变换 → 4. 关系聚合 →
    # 5. 领域特征 → 6. One-Hot → 7. 特征映射 (Quantile) + 特征矩阵
    nodes_df, links_df = load_data()
    nodes_df = handle_missing_and_outliers(nodes_df)
    nodes_df = apply_log_transform(nodes_df)
    nodes_df = aggregate_relational_features(nodes_df, links_df)
    nodes_df = compute_domain_features(nodes_df)
    nodes_df, encoding_info = apply_onehot_encoding(nodes_df)
    feature_matrix, feature_columns, feature_meta = build_feature_matrix(nodes_df)

    # 8. 导出
    export_results(feature_matrix, feature_meta, encoding_info, nodes_df)

    print("\n" + "=" * 70)
    print("  方向二处理完成！")
    print(f"  特征矩阵可用于: K-Means / DBSCAN 聚类, UMAP / t-SNE 降维")
    print(f"  输出行数: {feature_matrix.shape[0]:,} 家公司")
    print(f"  输出列数: {feature_matrix.shape[1]} 维特征向量")
    print("=" * 70)

    return feature_matrix, nodes_df


if __name__ == "__main__":
    main()