"""
VAST 2023 MC3 - Preprocessing Runner
=====================================
一键运行 preprocessing 流水线，输出清洗后的节点和边数据。

设计目的：
  提供一个简单的入口脚本，自动检测 Python 解释器路径，
  以子进程方式运行 preprocessing.main，避免编码问题影响主进程。

四个方向的分析脚本请自行运行（可在预处理完成后并行执行）：
  - 方向一: python 方向一/graph_topology.py
  - 方向二: python 方向二/feature_engineering.py
  - 方向三: python 方向三/entity_resolution.py
  - 方向四: python 方向四/graph_embedding.py

Usage:
  python run_all.py

注意：
  - 必须先运行本脚本生成 clean_nodes.json / clean_links.json
  - 四个方向依赖这些输出文件作为输入
  - 四个方向之间互相独立，可以并行运行
"""

import sys
import os
import subprocess
import time
from pathlib import Path
from datetime import datetime

# ── Windows 编码修正 ───────────────────────────────────────────────────
# Windows 控制台默认编码可能是 GBK (cp936)，而流水线输出大量 UTF-8 字符。
# 如果 stdout/stderr 不支持 UTF-8，print 会抛出 UnicodeEncodeError。
# 这里强制重配置为 utf-8，errors='replace' 保证不可编码字符被替换而非崩溃。
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Project root (D:\final_vis, preprocessing 的父目录)
# 必须指向项目根目录而非 preprocessing/，否则 python -m preprocessing.main 解析不到模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _find_python() -> Path:
    """Auto-detect Python interpreter path.

    检测优先级（从高到低）：
      1. 当前运行本脚本的 Python 解释器（sys.executable）— 最可靠
      2. 常见 Windows 安装路径（Python 3.11/3.12）
      3. PATH 环境变量中的 python/python3

    为什么不直接用 "python"？
      在某些 Windows 环境中，"python" 可能指向 Microsoft Store 的占位符
      或旧版本 Python 2.x。使用 sys.executable 是最可靠的选择。

    Returns
    -------
    Path — Python 可执行文件路径
    """
    # 策略 1：使用当前解释器
    current = Path(sys.executable)
    if current.exists():
        return current

    # 策略 2：常见安装路径（按可能性排序）
    known = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Python/Python311/python.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Python/Python312/python.exe",
        Path(r"C:\Python311\python.exe"),
        Path(r"C:\Python312\python.exe"),
    ]
    for p in known:
        if p.exists():
            return p

    # 策略 3：PATH 搜索（最后手段）
    for name in ["python", "python3"]:
        try:
            result = subprocess.run(
                ["where", name], capture_output=True, text=True, shell=True, timeout=5
            )
            if result.returncode == 0 and result.stdout.strip():
                return Path(result.stdout.strip().split("\n")[0].strip())
        except Exception:
            continue

    # 回退：期望 PATH 中有 python
    return Path("python")


def main():
    python_exe = _find_python()

    print("=" * 70)
    print("  VAST 2023 MC3 - Preprocessing Runner")
    print(f"  Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Python: {python_exe}")
    print(f"  Project: {PROJECT_ROOT}")
    print("=" * 70)

    # 如果 Python 解释器不存在，提示用户手动输入路径
    if not python_exe.exists():
        alt = input(f"\nPython not found: {python_exe}\n"
                     "Enter Python path (or Enter to quit): ").strip()
        if alt:
            python_exe = Path(alt)
        else:
            print("No Python path provided. Exiting.")
            return

    print(f"\n  Running: preprocessing (Load -> QA -> Clean -> Resolve -> "
          f"Graph -> Features -> Export)\n")

    # ── 以子进程方式运行 preprocessing.main ──
    # 为什么用 subprocess 而不是直接 import？
    #   1. 进程隔离：流水线崩溃不会影响 runner
    #   2. 编码隔离：PYTHONIOENCODING 环境变量确保子进程输出正确编码
    #   3. 超时保护：3600s (1小时) 的硬超时防止无限等待
    start = time.time()
    try:
        result = subprocess.run(
            [str(python_exe), "-m", "preprocessing.main"],
            cwd=str(PROJECT_ROOT),
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            text=True,
            encoding="utf-8",
            errors="replace",  # 不可解码字符 → U+FFFD 替换符
            timeout=3600,      # 1 小时超时（大图可能需要较长时间）
        )
        elapsed = time.time() - start

        if result.returncode == 0:
            print(f"\n  [OK] Preprocessing done ({elapsed:.0f}s)")
            print(f"\n  Output: preprocessing/output/")
        else:
            print(f"\n  [FAIL] Exit code: {result.returncode}")

    except subprocess.TimeoutExpired:
        print(f"\n  [FAIL] Timeout ({time.time() - start:.0f}s)")
    except Exception as e:
        print(f"\n  [FAIL] Exception: {e}")

    # 提示下一步操作
    print(f"\n  Next steps — run direction scripts manually:")
    print(f"    python 方向三/entity_resolution.py   # Entity resolution (fuzzy)")
    print(f"    python 方向一/graph_topology.py       # Graph topology")
    print(f"    python 方向二/feature_engineering.py  # Feature engineering")
    print(f"    python 方向四/graph_embedding.py      # Graph embedding")
    print(f"\n  End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)


if __name__ == "__main__":
    main()
