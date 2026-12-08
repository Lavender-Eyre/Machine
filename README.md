# Machine · 未知迷宫自主探索与离线观测位置学习

二维未知地图上的主动探索系统，提供 MuJoCo 三维显示、历史回放和离线强化学习实验。
机器人通过局部射线观测建立地图，选择有信息收益的安全观测位置，由 A* 执行移动；探索结束后前往目标，目标被证实不可达时按任务状态机处理返回。

**本目录是答辩代码整理版，不是 D4RL AntMaze 基准复现，也不是实机导航系统。** 当前默认使用静态地图；三维窗口是二维导航的可视化，未实现真实动力学底盘控制或 SLAM 定位估计。

## 1. 已实现内容

- 随机复杂迷宫；空白窗口手动选终点，或固定种子自动生成任务。
- 局部 RaySensor、未知/自由/障碍占据栅格、观测置信度及次数记录。
- Frontier 聚类、安全 Viewpoint、预测射线信息增益、重访惩罚和轻量巡回排序。
- 已知自由空间 A*、机器人足迹检查、可视直线路径简化、连续运动安全复查。
- 在线骨架拓扑与 Stage 标签；独立探索/目标搜索/导航/返回任务状态机。
- 逐步数据和持续多步的高层决策数据；BC 与 IQL 选择观测位置，A* 仍负责执行。
- 三维视图、机器人视角、小地图、热力图、曲线与回放。
- 路径长度、覆盖率、成功率、耗时分析与事后全图参考路线计算。

```text
真实环境 ──仅传感器访问──> 局部射线观测 → Occupancy Grid
                                            ↓
                               Frontier 聚类 → 安全观测位置
                                            ↓
                                Tour / 基线 / BC / IQL 选择
                                            ↓
                               A* + 足迹检查 → 移动并重新观测
                                            ↓
                          在线完成审计 → 目标导航 / 目标搜索 / 返回

观测地图 → Topology + Stage → 特征、标注与分析
控制轨迹 → 数据采集 → 离线训练 → 保留地图评测
```

## 2. 安装

已验证的工作环境为 WSL Ubuntu、Python 3.10.21；依赖文件记录整理时的已安装版本。
以下为新环境安装方法；本次整理在已有环境执行验证，未声称已完成全新环境安装测试。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# 三维显示及全部可视化测试
python -m pip install -r requirements-viewer.txt
# 离线学习：CPU 版本；使用 GPU 时按自己的 PyTorch 环境安装
python -m pip install -r requirements-learning.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

三维交互需要显示服务和 OpenGL，WSL 可使用 WSLg。无桌面服务器先用 `--headless`。
无界面图像导出或完整测试可设置 `MUJOCO_GL=egl`；需要系统支持 EGL。仿真无界面运行本身不依赖 MuJoCo。

## 3. 快速运行

所有命令均在本目录根部执行。先创建输出目录，生成文件不进入版本管理。

```bash
mkdir -p outputs
# 无窗口运行：固定种子便于复核；不执行耗时的事后参考路径搜索
python demo.py --headless --auto-goal --size 40 --seed 20003   --max-steps 5000 --no-coverage-benchmark --output outputs/smoke.pkl

# 交互三维：先在空白窗口点击终点，然后开始探索
python demo.py --view 3d --size 80 --seed 20003 --output outputs/interactive.pkl

# 生成回放；速度只改变显示速度，不改变导航决策
python demo.py --auto-goal --view 3d --size 40 --seed 20003 --speed 16   --replay-output outputs/exploration.replay.npz --output outputs/exploration.pkl
python demo.py --replay outputs/exploration.replay.npz --speed 16
```

默认 `tour` 可跳过极少信息的残余区域。严格覆盖实验增加
`--complete-coverage --residual-cell-limit 0`。学习实验还关闭额外密集补扫
`--no-detail-scan`，不同协议的路径长度不能直接比较。窗口在到达目标后保留，手动关闭。

完整参数：`python demo.py --help`。关键演示步骤见 [demos/README.md](demos/README.md)。

## 4. 代码结构

为了保留原入口和实验源码哈希，运行模块保持在根目录；测试集中到 `tests/`，没有为目录美观重写导航算法。

| 模块/目录 | 主要职责 |
|---|---|
| `demo.py` | 程序入口、手动目标、任务状态机、扫描/决策/移动循环 |
| `maze_env.py`, `sensor.py`, `mapping.py` | 环境、局部射线观测、在线占据地图 |
| `frontier.py` | 边界聚类、安全候选、预测信息增益及失败/访问记忆 |
| `exploration_tour.py`, `comparison_policy.py` | 巡回探索与共享候选基线 |
| `astar.py`, `robot.py` | 已知自由空间规划、平滑、安全移动 |
| `topology_graph.py`, `stage.py` | 骨架拓扑与在线阶段标签 |
| `state.py`, `dataset.py` | 状态编码、逐步轨迹与终止语义 |
| `offline_rl/highlevel_*.py` | 当前观测位置学习：编码、采集、BC/IQL、评测和报告 |
| `viewer_3d.py`, `visual_*.py`, `robot_camera.py` | 三维显示、信息面板和回放 |
| `coverage_benchmark.py`, `runtime_metrics.py` | 事后参考路径、运行耗时统计 |
| `tests/` | 导航、安全、数据、学习和显示回归测试 |
| `docs/` | 架构、复现、维护、源码清单和整理验证记录 |
| `demos/` | 答辩演示说明；`media/` 预留经过核对的图片/视频 |
| `results/` | 既有实验的轻量统计证据，不含训练数据和模型 |

详细文件与函数索引：[CODE_MAP.md](CODE_MAP.md)。当前学习说明：[HIGHLEVEL_README.md](offline_rl/HIGHLEVEL_README.md)。
历史连续位移学习及兼容文件的保留原因见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 5. 检查与测试

```bash
python scripts/check_source.py
MUJOCO_GL=egl MPLBACKEND=Agg python -m unittest discover -s tests -t . -v
```

完整测试需要安装显示与学习依赖；即使不弹窗，部分测试会构造 MuJoCo 场景。
本次实际结果见 [docs/VALIDATION.md](docs/VALIDATION.md)。源码检查会核对当前导航模块与整理前快照的哈希，测试仅修改导入路径和夹具位置。

## 6. 离线学习与已有结果

模型选择安全候选索引，不输出机器人位移。采集/训练/评测命令与协议见
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)。本整理版不捆绑训练数据和 checkpoint，需按步骤重新采集训练，或另行提供经过核对的实验产物。

以下为既有 15 张保留地图评测（40/60/80 各 5 张），不是此次整理新训练的结果：

| 策略 | 到达目标 | 平均可达自由区域覆盖率 | 平均路径长度（格） |
|---|---:|---:|---:|
| Balanced | 15/15 | 100% | 1062.23 |
| IQL + A* | 15/15 | 100% | 1124.48 |
| BC + A* | 15/15 | 100% | 1253.91 |

原始统计见 [results/evaluation.json](results/evaluation.json)。IQL 路径比 BC 短约 10.32%，但比 Balanced 长约 5.86%；当前不能声称学习策略优于启发式或得到最优探索路线。单训练种子、小规模同分布测试也不构成实机可靠性证明。

## 7. 指标与边界

- `known_grid_coverage` 是全部格子的已知比例，包含墙；不是可达自由区域覆盖率。
- 真实可达自由区域覆盖率由评测器事后读取环境真值计算，不提供给在线策略。
- Stage 是标签，不能直接决定探索完成；到达目标也不单独代表完成覆盖。
- 参考路线可能是启发式上界或有限预算搜索结果；未证明最优时不能称为“理论最短路径”。
- 地图置信度表示观测状态；当前没有里程计漂移估计、EKF 或真实 SLAM 定位协方差。

## 8. 提交与后续答辩材料

本仓库收录答辩整理版源码、测试、复现文档及轻量历史评测记录。整理基于 2026-12-08 的工作工程快照。
原工程保留不动，未复制历史备份、缓存、大型数据集及模型。
演示视频和 LaTeX 书面报告尚未制作；这里提供可运行演示入口与素材目录，不把占位文件当成已完成成果。
本目录未擅自指定开源许可证；正式发布前由项目作者确认授权方式。
