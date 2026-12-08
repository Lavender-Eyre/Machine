# 整理验证记录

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

本次没有修改导航算法、重新训练或重跑完整 60 回合评测。固定种子成功仅验证整理后的入口与闭环能运行，不是任意地图成功率保证。没有在全新 Python 环境重新安装依赖；没有重新录制视频，也没有撰写 LaTeX 报告。

检查中未发现常见 GitHub token 或私钥标识；这不是形式化的安全审计。代码包不包含 .git、数据集、checkpoint、历史备份或运行生成物。上述检查完成于本地整理阶段；随后在发布目录提交源码，原工程不受影响。
