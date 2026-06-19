"""
VAST 2023 MC3 — Data Preprocessing Package
==========================================

组员A: Data Engineer / Algorithm Brain

This package performs comprehensive data preprocessing on the CatchNet
knowledge graph: loading, quality analysis, cleaning, entity resolution,
graph construction, feature engineering, and data export.

管道阶段 (Pipeline Stages):
  1. LOAD    — 解析 JSON，标准化嵌套列表格式 (loader.py)
  2. ANALYZE — 生成数据质量报告 (quality.py)
  3. CLEAN   — 修正不一致、提取隐式 Person 节点 (cleaner.py)
  4. RESOLVE — 按 (名称, 国家) 合并重复实体记录 (resolver.py)
  5. BUILD   — 构建 NetworkX 图，提取连通分量 (graph_builder.py)
  6. FEATURE — 计算节点级和组级特征向量 (features.py)
  7. EXPORT  — 输出清洗数据、特征表、报告给下游 (exporter.py)

Usage:
    python -m preprocessing.main

Or:
    cd D:\final_vis
    python preprocessing\main.py

Dependencies:
    - shared_config.py (project root) — 统一常量定义
    - 所有方向脚本的输入都来自本包的 output/ 目录
"""
