# 未知迷宫自主探索

机器人只知道起点和终点。每走一步，它用 32 束射线更新局部地图，寻找还能看见未知区域的位置。高层策略决定下一站，A* 在已知空地上规划路线，执行器沿途检查车身能否通过。

![同一时刻的三维场景和二维观测地图](demos/overview.png)

左侧是 MuJoCo 根据已观测区域绘制的场景，右侧是规划器使用的栅格图。蓝绿色折线记录实际轨迹，绿色点标出探索前沿。仿真提供位姿，导航在二维地图上完成。

[三维探索 · 18 秒](demos/media/01_mujoco_exploration.mp4) ｜ [探索到终点 · 22 秒](demos/media/02_tour_to_goal.mp4) ｜ [地图查询 · 16 秒](demos/media/04_map_inspector.mp4) ｜ [BC 与 IQL 同图对照 · 25 秒](demos/media/03_iql_bc.mp4)

## 运行一局

以下命令在仓库根目录执行。实验使用 Ubuntu 和 Python 3.10。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p outputs
python demo.py --headless --auto-goal --size 40 --seed 20003 \
  --max-steps 5000 --no-coverage-benchmark --output outputs/tour.pkl
```

有图形界面时，可打开三维窗口，在空白地图上指定终点。按 M 切换小地图，V 切换车载视角，H 查看观测置信度。

```bash
python -m pip install -r requirements-viewer.txt
python demo.py --view 3d --size 80 --seed 20003 --output outputs/interactive.pkl
```

### 用训练好的策略选点

`training.zip` 包含示范数据、BC 和 IQL 权重。解包程序先校验 SHA-256，已有同名目录时停止。只需解包一次。

```bash
python -m pip install -r requirements-learning.txt --extra-index-url https://download.pytorch.org/whl/cpu
python scripts/restore.py training
python scripts/verify_existing_run.py --source . --run runs/hierarchical_20261017
```

最后一条命令会检查训练记录，并让 BC 和 IQL 各跑一局。需要查看学习策略的三维运行过程时，参照[演示与回放](demos/README.md)。

## 同一个路口，为什么走了两条路

![多回环迷宫第 22 步的两个选择](demos/decision.png)

地图 40011 上，两种策略在第 22 步遇到同一批 32 个候选。BC 选了右下方的点，预计可以多看 306 格，需要走 21 格。IQL 选择左侧，预计多看 292 格，只需走 11 格。前一段相差 10 格，最终相差 344 格。进入不同的通道后，两者看到的地图和下一轮候选也随之改变。

BC 学习示范选择的候选编号。IQL 根据长期回报估计给示范加权。部署时，两者都选策略网络得分最高的有效点，沿用同一套候选生成和运动控制。[第 22 步的候选与打分](results/decision_40011.json)

## 实验结果

在 90 张新地图上，Balanced、BC 和 IQL 均完成 90 局，Random 完成 70 局。成功要求看到至少 99% 的可达空地并到达终点。下表按相同地图比较实际路程，以 Balanced 为基准，负值表示路程更短。

| 测试条件 | 地图数 | BC | IQL |
|---|---:|---:|---:|
| G1　相同尺寸，更换布局 | 30 | +14.08% | +2.21% |
| G2　边长 50、70 | 20 | +16.10% | +3.63% |
| G2　边长 100 | 10 | +33.56% | +8.90% |
| G3　树状、多回环、窄门房间 | 30 | +5.15% | −4.60% |

IQL 在 10 张多回环图中有 9 张走得更短。在边长 100 的大图上，IQL 平均多走约 333 格，其中约 290 格发生在九成覆盖之后。

**优势加权消融**单独比较完整 IQL 和去加权 IQL。三个训练种子在原 90 图上平均缩短 8.95%。另外 30 张独立地图产生 90 对结果，完整模型有 69 对更短，平均缩短 10.22%。每局平均节省 271.67 格，约 81% 发生在达到九成覆盖之前。

[实验表格与轨迹](results/README.md) ｜ [复现实验](docs/REPRODUCIBILITY.md) ｜ [测试记录](docs/VALIDATION.md)

## 代码与材料

| 内容 | 入口 |
|---|---|
| 任务控制与环境 | [demo.py](demo.py)、[maze_env.py](maze_env.py) |
| 射线扫描与地图更新 | [sensor.py](sensor.py)、[mapping.py](mapping.py) |
| 前沿、拓扑和选点 | [frontier.py](frontier.py)、[topology_graph.py](topology_graph.py)、[exploration_tour.py](exploration_tour.py) |
| 路径搜索与执行 | [astar.py](astar.py)、[robot.py](robot.py) |
| 高层策略训练 | [offline_rl](offline_rl/HIGHLEVEL_README.md) |
| 泛化与消融 | [G1、G2](run_generalization_v1.py)、[G3](run_generalization_g3.py)、[三种子](scripts/ablation_three_seeds.py)、[独立验证](scripts/ablation_holdout30.py) |
| 项目说明 | [系统架构](docs/ARCHITECTURE.md)、[代码索引](CODE_MAP.md)、[技术报告](docs/technical-report.docx)、[方法与公式](docs/methods.docx) |
| 课程答辩 | [演示文稿（内嵌视频）](docs/presentation.pptx)、[逐页讲稿](docs/talk.docx) |

实验范围限于静态迷宫。三维窗口用于展示已知场景，真实车辆的动力学、定位漂移和动态障碍仍需单独验证。
