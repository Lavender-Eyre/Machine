# 运行检查

## 2026-12-17 归档与模型

在 Ubuntu 下用 Python 3.10 和 CPU 版 PyTorch 检查。回归测试共 298 项，包含原有 295 项和 3 项固定地图评测测试。

| 地图 | BC 路程（格） | IQL 路程（格） | 任务结果 |
|---|---:|---:|---|
| 原测试图 20003 | 350.16 | 261.60 | 均到达终点，覆盖全部可达空地 |
| 多回环图 40011 | 1,463 | 1,119 | 均成功，路程与原记录一致 |

用归档轨迹核对 90 张泛化图的成功数，复算原图 270 对和独立图 90 对的路程。完整 IQL 相对去加权版平均缩短 8.95% 和 10.22%。全量统计来自保存的实验，重跑检查选用了表中的两张图。

[复现步骤](REPRODUCIBILITY.md)

## 2026-12-08 原始代码检查

验证日期：2026-12-08。环境：现有 WSL Ubuntu / Python 3.10.21 / antmaze 环境。

| 检查 | 实际结果 |
|---|---|
| 整理前源码一致性 | 原工程 75 个源码/测试文件 hash 未改变 |
| 生产模块 | 整理版 42 个生产模块与原工程逐字节一致 |
| 测试布局 | 33 个测试文件集中到 tests；仅修正导入路径和历史夹具位置 |
| 语法与清单检查 | 通过；生产源码及冻结夹具 hash 一致 |
| 完整回归 | 295 项，54.842 秒，全部通过，无跳过 |
| CLI 入口 | demo、highlevel_collect/train/evaluate/report 的 --help 均成功 |
| Markdown 本地链接 | 全部现存；未打包历史产物明确标为文字路径 |
| 固定种子闭环 | 40×40，seed=20003，Tour，219 步，goal_reached |
| 路径/终点误差 | 209.614 格 / 0 格；运动拒绝 0 次 |
| 已知栅格比例 | 0.900625，包含墙；不是事后可达自由覆盖率 |

测试命令：

```bash
python scripts/check_source.py
MUJOCO_GL=egl MPLBACKEND=Agg python -m unittest discover -s tests -t . -v
python demo.py --headless --auto-goal --size 40 --seed 20003 --max-steps 5000 --no-coverage-benchmark --output outputs/smoke.pkl
```

详细测试记录见 [validation_tests.txt](validation_tests.txt)，机器可读结果见 [validation.json](validation.json)。
