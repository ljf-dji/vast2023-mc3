# VAST Challenge 2023 · Mini Challenge 3

基于知识图谱的 **IUU（非法捕鱼）企业网络可视化分析系统**。

## 项目简介

IEEE VAST Challenge 2023 MC3 要求从 CatchNet 知识图谱中挖掘涉嫌 IUU 捕鱼的企业网络。本项目从图拓扑、特征工程、实体消歧、图嵌入四个互补角度进行数据预处理与交互式可视化分析。

## 项目结构

```
├── shared_config.py            # 全局共享配置
├── preprocessing/              # 数据预处理管线
│   ├── main.py                 # 主入口
│   ├── loader.py               # 数据加载
│   ├── cleaner.py              # 数据清洗
│   ├── resolver.py             # 实体解析
│   ├── graph_builder.py        # 图构建
│   ├── features.py             # 特征提取
│   ├── quality.py              # 质量检查
│   ├── exporter.py             # 数据导出
│   ├── run_all.py              # 一键运行
│   └── output/                 # 预处理输出（各方向的输入）
├── 方向一/                     # 图拓扑结构分析
│   ├── graph_topology.py       # 拓扑特征计算脚本
│   ├── index.html              # 交互式可视化页面
│   └── output/topo_data.json   # 拓扑数据
├── 方向二/                     # 多维特征工程
│   ├── feature_engineering.py  # 特征工程脚本
│   ├── index.html              # 交互式可视化页面
│   └── output/                 # 特征数据
├── 方向三/                     # 实体消歧与合并
│   ├── entity_resolution.py    # 实体消歧脚本
│   ├── index.html              # 交互式可视化页面
│   └── output/                 # 消歧结果
└── 方向四/                     # 图嵌入聚类
    ├── graph_embedding.py      # Node2Vec 嵌入脚本
    ├── index.html              # 交互式可视化页面
    └── output/                 # 嵌入向量
```

## 四个分析方向

| 方向 | 核心思路 | 技术栈 |
|------|---------|--------|
| **方向一·图拓扑** | 计算中心性、连通分量、循环持股检测，挖掘结构异常 | NetworkX, Pandas |
| **方向二·特征工程** | 属性聚合、独热编码、标准化，构建特征矩阵 | Pandas, Scikit-learn |
| **方向三·实体消歧** | 文本标准化 + 模糊匹配，合并重复实体 | rapidfuzz, Pandas |
| **方向四·图嵌入** | Node2Vec 生成节点向量，降维聚类发现隐式模式 | node2vec, gensim |

## 运行方式

### 1. 数据预处理

```bash
cd preprocessing
python main.py
```

输出 `output/clean_nodes.json` 和 `output/clean_links.json`，供各方向使用。

### 2. 各方向独立运行

```bash
cd 方向一 && python graph_topology.py     # 拓扑分析
cd 方向二 && python feature_engineering.py # 特征工程
cd 方向三 && python entity_resolution.py   # 实体消歧
cd 方向四 && python graph_embedding.py     # 图嵌入
```

### 3. 查看可视化

在每个方向目录下启动本地服务器，浏览器打开对应 `index.html` 即可。

```bash
cd 方向一 && python -m http.server 8000
# 打开 http://localhost:8000/index.html
```

## 依赖

- Python 3.9+
- NetworkX
- Pandas
- NumPy
- Scikit-learn
- node2vec / gensim
- rapidfuzz
```

