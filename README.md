# 未知迷宫中的自主探索与分层导航

机器人拿到一个终点坐标，却不知道墙和通道在哪里。它用局部扫描逐步建图，在能安全到达的位置中选择下一处观测点。探索结束后，机器人驶向终点。如果确认终点不可达，默认完成主要探索后沿已知通道返航。

[代码导读](CODE_MAP.md) · [系统架构](docs/ARCHITECTURE.md) · [演示与回放](demos/README.md) · [实验数据](results/README.md) · [复现步骤](docs/REPRODUCIBILITY.md) · [技术报告与答辩材料](docs/README.md)

## 系统演示

点击画面打开 MP4。四段录像共 81 秒，保存在 [demos/media/](demos/media/)，下载后可离线播放。

| [01　局部扫描与三维建图 · 18 秒](demos/media/01_mujoco_exploration.mp4) | [02　从探索切换到终点导航 · 22 秒](demos/media/02_tour_to_goal.mp4) |
|:---:|:---:|
| [![转过墙角后，三维场景与小地图同步更新](demos/previews/01_mujoco_exploration.png)](demos/media/01_mujoco_exploration.mp4) | [![探索结束，机器人沿已知通道驶向终点](demos/previews/02_tour_to_goal.png)](demos/media/02_tour_to_goal.mp4) |
| **[03　IQL 与 BC 同图选点 · 25 秒](demos/media/03_iql_bc.mp4)** | **[04　热力图、逐格查询与历史回放 · 16 秒](demos/media/04_map_inspector.mp4)** |
| [![多回环迷宫中两种策略的路线分歧](demos/previews/03_iql_bc.png)](demos/media/03_iql_bc.mp4) | [![查看每格观测次数和选定时间段内的探索进度](demos/previews/04_map_inspector.png)](demos/media/04_map_inspector.mp4) |

## 代码结构

从 [demo.py 的 run()](demo.py#L115) 读起。每个控制步都可能发现新通道，下一次选点和规划随观测更新。仿真提供位姿，导航在二维栅格上进行。MuJoCo 根据当时已知的地图绘制三维场景。

```text
Machine/
├── demo.py                           任务主循环、模式切换与退出条件
├── maze_env.py                       迷宫、起终点与射线检测
├── sensor.py, mapping.py             局部扫描与占据栅格
├── frontier.py, topology_graph.py    前沿与通道连通关系
├── exploration_tour.py               默认巡回探索策略
├── comparison_policy.py              对照策略与公共候选点
├── astar.py, robot.py                路径搜索、足迹检查与运动执行
├── viewer_3d.py, visual_*.py         三维显示、信息面板与历史记录
├── offline_rl/                       高层选点的示范采集、训练与评测
├── run_generalization_*.py           新布局、新尺寸和新结构评测
├── scripts/                          归档恢复、结果校验与消融实验
├── tests/                            单元测试、集成测试与历史对照
├── artifacts/                        模型、地图、轨迹压缩包及校验值
├── results/                          实验表格、图表与逐图记录
├── demos/                            演示录像、预览图与回放说明
└── docs/                             架构、算法、复现说明和课程材料
```

### 一次导航决策经过哪些模块

| 环节 | 核心逻辑 | 源码 |
|---|---|---|
| 生成与感知 | 环境生成迷宫。机器人用 32 束射线扫描附近区域，沿途更新空地与障碍，遮挡后的格子仍为未知。 | [环境](maze_env.py) · [扫描](sensor.py) · [建图](mapping.py) |
| 找到观测点 | 聚类已知空地与未知区的交界，筛选可达的观测位置。拓扑图记录已观测通道的分支与连接。 | [前沿](frontier.py) · [拓扑](topology_graph.py) |
| 决定去哪里 | 默认 Tour 滚动安排访问顺序。实验可切换为启发式或学习策略，从公共候选中选一个点。 | [Tour](exploration_tour.py) · [对照策略](comparison_policy.py) · [BC 与 IQL](offline_rl/README.md) |
| 决定怎么走 | A\* 在已知空地搜索路径，检查机器人半径、安全余量和相邻位置间的移动线段。执行后重新扫描。 | [A\*](astar.py) · [运动](robot.py) |
| 判断何时结束 | 检查剩余探索收益和终点可达性，决定继续探索、搜索终点、驶向终点或返航。 | [任务控制](demo.py) · [结束条件](docs/EXPLORATION_POLICY.md) |

[完整模块与函数索引](CODE_MAP.md) · [实验脚本](scripts/README.md) · [归档内容](artifacts/README.md) · [测试目录](tests/README.md)

## 运行一局

以下命令使用 Ubuntu 或 WSL 下的 Python 3.10。默认 Tour 策略无需训练权重，也可在没有图形界面的环境运行。

```bash
git clone https://github.com/Lavender-Eyre/Machine.git
cd Machine
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p outputs
python demo.py --headless --auto-goal --size 40 --seed 20003 \
  --max-steps 5000 --no-coverage-benchmark --output outputs/tour.pkl
```

在此配置下，参考结果为 `goal_reached`，共 219 步，路程约 209.61 格。轨迹保存在 `outputs/tour.pkl`。

### 打开三维窗口

需要 OpenGL 和图形桌面，WSL 可使用 WSLg。运行后先在二维窗口点击终点。按 `M` 切换小地图，`V` 切换车载视角，`H` 切换地面置信度着色。

```bash
python -m pip install -r requirements-viewer.txt
python demo.py --view 3d --size 80 --seed 20003 --output outputs/interactive.pkl
```

### 复算视频 03 的两条路线

在首次使用时安装学习依赖并解包训练和泛化归档。已恢复的包可跳过相应的 `restore.py` 命令。最后一条命令会载入固定地图与两份模型，无需窗口。

```bash
python -m pip install -r requirements-learning.txt --extra-index-url https://download.pytorch.org/whl/cpu
python scripts/restore.py training
python scripts/restore.py generalization
python scripts/replay_map.py G3_loops_60_40011
```

第 22 步，两种策略面对同一批 32 个候选点。行为克隆（BC）模仿示范，选择预计可多观察 306 格、到达代价为 21 格的位置。隐式 Q 学习（IQL）在训练时根据长期回报对示范加权，选中预计可多观察 292 格、到达代价为 11 格的位置。后续观测随路线分化，最终 BC 走了 1,463 格，IQL 走了 1,119 格。[选点图解](demos/README.md) · [原始候选与打分](results/decision_40011.json)

## 实验结果

**泛化评测**　在 90 张新图上，Balanced、BC、IQL 各成功 90 局，Random 成功 70 局。成功要求覆盖至少 99% 的可达空地并到达终点。下表按同图配对计算相对 Balanced 的平均路程变化，负值表示更短。

| 测试条件 | 地图数 | BC | IQL |
|---|---:|---:|---:|
| G1　相同尺寸，更换布局 | 30 | +14.08% | +2.21% |
| G2　边长 50、70 | 20 | +16.10% | +3.63% |
| G2　边长 100 | 10 | +33.56% | +8.90% |
| G3　树状、多回环、窄门房间 | 30 | +5.15% | −4.60% |

IQL 在 10 张多回环图中有 9 张比 Balanced 走得更短。边长 100 时，IQL 平均多走约 333 格，其中约 290 格发生在九成覆盖之后。

**优势加权消融**　保持训练数据、种子和执行器一致，仅将 IQL 策略损失的样本权重固定为 1 作为对照。三个种子在原 90 图上，完整模型平均缩短 8.95%。另用 30 张独立地图验证，90 组同图同种子配对中有 69 组更短，平均缩短 10.22%。三个种子复用了同一批地图。

## 代码检查

已在 Ubuntu、Python 3.10 环境通过 301 项测试。安装基础、显示和学习依赖后，在仓库根目录运行以下命令。

```bash
python scripts/check_source.py
MUJOCO_GL=egl MPLBACKEND=Agg python -m unittest discover -s tests -t . -v
```

[分组统计与轨迹](results/README.md) · [训练和评测命令](docs/REPRODUCIBILITY.md) · [回归测试与验证记录](docs/VALIDATION.md)

本项目验证范围为静态迷宫和已知位姿的仿真环境。真实车辆动力学、定位误差及动态障碍尚未验证。
