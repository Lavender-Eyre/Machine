# 未知迷宫自主探索与分层导航 · 代码导读

[运行入口](README.md) · [演示视频](demos/README.md) · [实验结果](results/README.md) · [复现步骤](docs/REPRODUCIBILITY.md) · [测试索引](tests/)

从 [demo.py 的 `run()`](demo.py#L115) 开始。系统在静态二维迷宫中运行，仿真器提供机器人位姿。机器人只收到局部扫描结果，高层策略决定去哪里观察，底层规划器决定如何安全到达。一轮选点通常对应多个移动步。

```mermaid
flowchart LR
  A["局部扫描"] --> B["占据栅格"]
  B --> C["前沿与候选生成"]
  B --> D["拓扑与阶段特征"]
  C --> E["高层选点"]
  D -.-> E
  E --> F["A* 与足迹检查"]
  F --> G["执行位移"]
  G --> A
```

## 1. 从局部观测到候选点

| 环节 | 源码入口 | 数据如何变化 |
|---|---|---|
| 构造环境 | [Maze2D.generate_map](maze_env.py#L126) · [sample_distant_goal](maze_env.py#L243) | 递归分割房间，开门、连通分区，再尝试加入 L 形隔墙。实验自动采样起终点，交互运行可[手选终点](demo.py#L21)。 |
| 扫描与建图 | [RaySensor.scan](sensor.py#L28) · [Maze2D.raycast](maze_env.py#L393) · [OccupancyGrid.update](mapping.py#L27) | 基础扫描发出 32 条射线，量程 12 格，遇墙停止。栅格用 `-1 / 0 / 1` 表示未知、自由、障碍。每次扫描对同一格只计一次观测。 |
| 找到前沿 | [FrontierDetector.detect](frontier.py#L75) · [predicted_observations](frontier.py#L228) | 把八邻域接触未知区的自由格聚成前沿。从附近可站立的位置预测能看到的未知格数，已知墙体会遮挡视线。 |
| 提取拓扑 | [CellGraph.build](topology_graph.py#L258) · [StageDetector.update](stage.py#L32) | 将自由区细化成骨架，提取端点、交叉点与连边。结构变化和新增观测用于标记探索阶段。节点数量、候选到最近节点的距离等也进入模型。 |

位置在接口中写作 `(x, y)`，读取数组时用 `grid[y, x]`。[observe](demo.py#L242) 在观测地图变化时更新前沿和拓扑。界面中的 `coverage` 是全图已知格比例，包含墙体。

## 2. 选择下一处观测位置

[FrontierDetector.select_viewpoint](frontier.py#L316) 分派选点策略。**前沿标出未知区的边界，机器人驶向能看见这片区域的安全观测点。**

- 默认演示使用 [Tour](exploration_tour.py#L148)。它综合可通行距离、重复路段和新增信息，为多个观测点[安排访问顺序](exploration_tour.py#L86)，先执行当前一段。
- [比较策略](comparison_policy.py#L89) 为候选检查可达性，计算预测收益、路径代价、风险和重访程度。命令行可选 `nearest`、`gain` 或 `balanced`。
- 四种方法在评测时统一经过 [HighLevelSelector.select](offline_rl/highlevel_adapter.py#L132)。[空间采样](offline_rl/highlevel_adapter.py#L30) 保留至多 32 个候选，再由 Balanced 加权打分、Random 随机抽取，或由 BC、IQL 的策略网络选出有效索引。

### 一次真实选点

[多回环地图 40011 的决策记录](results/decision_40011.json)中，第 22 步两种模型都在 `(27, 52)`，收到相同的 32 个候选。用 `action` 作为从 0 开始的下标，可以在 `positions` 与 `features` 中查到各自选择。

| 模型 | action | 观测点 | 预测可见未知格数 | 规划路径代价（格） |
|---|---:|---|---:|---:|
| BC | 20 | (36, 40) | 306 | 21 |
| IQL | 1 | (16, 52) | 292 | 11 |

这一次 IQL 选择的路线代价少 10 格，预测收益少 14 格。这里的代价在路径简化前计算。[整局实测路程](results/generalization/paired_maps.csv)为 BC 1,463 格、IQL 1,119 格，差距来自整段探索与导航过程。可用 [replay_map.py](scripts/replay_map.py#L14) 重跑这张图。

## 3. 路径执行与任务切换

1. [AStar.search](astar.py#L190) 在[满足足迹约束的自由格](astar.py#L93)上做四连通搜索，启发函数为曼哈顿距离。默认机器人半径为 0.20 格，安全余量为 0.05 格。
2. [smooth_path](astar.py#L127) 尝试用直线跳过多余转折。[motion_is_free](astar.py#L88) 检查圆形机器人沿整段路径扫过的区域，防止穿过未知格或擦墙。
3. [移动分支](demo.py#L524) 在 [Robot.move_to](robot.py#L14) 前后分别检查计划线段与实际位移。若检查失败，保留原位置并清空路线。路程只累计接受的位移，运动拒绝次数单独记录。

| 任务模式 | 何时切换 |
|---|---|
| [explore](demo.py#L432) | 目标仍有收益时沿原路线前进。常规选点为空时扩大搜索范围，检查是否还有可达的有效视点，完成后进入终点搜索。 |
| [goal_search](demo.py#L500) | 已知地形上有安全路线就转入 `navigate`。否则继续观测，若可用视点也已耗尽则返航。 |
| [navigate](demo.py#L564) | 前往终点。途中新扫描若揭示有价值的区域，重新选点并恢复 `explore`。 |
| [return](demo.py#L298) | 终点已判无效或无法继续寻找安全路线时，沿已知自由空间返回起点。没有安全返航路径时单独报告失败。 |

任务模式 `mode` 控制下一步动作，阶段标签 `stage` 描述探索进度，回合状态 `status` 记录最终结果。相关测试见[完成条件](tests/test_completion_certificate.py)和[无效终点处理](tests/test_invalid_goal_exploration.py)。

## 4. 从示范轨迹训练 BC 和 IQL

| 环节 | 源码入口 | 核心处理 |
|---|---|---|
| 采集 | [highlevel_collect.py](offline_rl/highlevel_collect.py#L157) · [run_episode](offline_rl/highlevel_collect.py#L27) | Balanced 和 Gain 各以 15% 的概率随机选点，生成示范。按地图种子划分训练、验证和测试集。 |
| 构造样本 | [encode_candidates](offline_rl/highlevel_adapter.py#L45) · [end_episode](offline_rl/highlevel_adapter.py#L167) | 每个决策包含 22 维全局信息、至多 32 行的 16 维候选特征及有效位置掩码。两次选点之间累计折扣奖励，若持续 `k` 步，后续价值按 `γ^k` 折扣。 |
| 训练 | [load_dataset](offline_rl/highlevel_train.py#L40) · [BC.update](offline_rl/highlevel_model.py#L197) · [IQL.update](offline_rl/highlevel_model.py#L253) | BC 用交叉熵学习示范选择。IQL 训练双 Q 网络与状态价值 V，用优势 `min(Q₁, Q₂) − V` 给示范加权。估计回报高于当前状态基准的动作获得更大权重。 |
| 部署 | [from_checkpoint](offline_rl/highlevel_adapter.py#L105) · [act](offline_rl/highlevel_model.py#L161) | 校验权重与特征定义，屏蔽无效候选，返回策略网络评分最高的索引。路径检查、移动和终点判断仍由同一套控制器执行。 |

逐步轨迹由 [get_state](state.py#L4) 和 [OfflineDataset](dataset.py#L27) 保存，记录每一步的栅格状态、位移和奖励。高层训练使用上表中的选点样本。训练参数与数据规模见[高层学习说明](offline_rl/HIGHLEVEL_README.md)。

## 5. 实验代码与记录

正式评测采用[严格覆盖配置](offline_rl/highlevel_collect.py#L54)，关闭额外密集补扫，残留阈值为 0。回合结束后用真值计算[可达自由区覆盖率](offline_rl/highlevel_collect.py#L62)。泛化和消融实验要求到达终点且覆盖至少 99%（`task_success_99`）。

| 实验 | 入口 | 对照方式 |
|---|---|---|
| 原始测试与复测 | [highlevel_evaluate.py](offline_rl/highlevel_evaluate.py#L44) · [highlevel_report.py](offline_rl/highlevel_report.py#L236) | [原始 15 图结果](results/evaluation.json)单独用于复测核对。原始脚本同时记录 95% 和 99% 两种阈值，[配对汇总](offline_rl/highlevel_evaluate.py#L27)采用 95%。 |
| G1、G2 | [build_suite](run_generalization_v1.py#L107) · [evaluate_one](run_generalization_v1.py#L153) | G1 更换布局，G2 改用边长 50、70、100。每组 30 张，四种策略读取冻结地图与起终点。 |
| G3 | [generate](run_generalization_g3.py#L22) | 树状通道、多回环、窄门房间各 10 张。[三组泛化统计](results/generalization/summary.csv)都以 Balanced 为路程对照。 |
| 优势加权消融 | [run_arm](scripts/ablation_three_seeds.py#L30) · [phase](scripts/ablation_holdout30.py#L32) · [combine](scripts/ablation_holdout30.py#L49) | 将 IQL 策略损失的样本权重置为 1，按同图、同训练种子配对。用首次达到 90% 覆盖的位置划分前后段，分别看[原 90 图](results/ablation/original90_pairs.csv)与[独立 30 图](results/ablation/holdout30_pairs.csv)。 |

路程比只比较双方都成功的回合。消融的 90% 分段点与在线 `stage` 标签分别计算。原 90 图中，种子 20261018 的去加权策略与 BC 经参数比对一致，因此[复用了该种子的 BC 轨迹](scripts/ablation_three_seeds.py#L150)。独立验证用三组完整与去加权模型重新执行，共 180 回合。归档与核对命令见[脚本说明](scripts/)。

## 6. 三维显示与历史回放

- [Maze3DViewer](viewer_3d.py#L107) 按已观测栅格构建三维场景，[机器人视角](viewer_3d.py#L340)显示当前朝向的画面。交互方式见[三维操作说明](docs/THREE_D_VIEW.md)。
- [ExplorationHistory](visual_history.py#L171) 保存各帧地图、位姿、扫描与计划路径。[replay_session](viewer_3d.py#L845) 读取历史，结合[观测热力图](visual_dashboard.py#L337)、[逐格查询](visual_dashboard.py#L568)和[区间统计](visual_metrics.py#L134)定位重复经过的路段。
- [RuntimeMetrics](runtime_metrics.py#L7) 分项记录计算和绘制耗时。[CoverageBenchmark](coverage_benchmark.py#L231) 可在回合结束后利用完整地图构造参考路线，结果须结合求解状态解读。

[早期连续动作学习记录](offline_rl/LEGACY_CONTINUOUS.md)与[旧拓扑实现](legacy_topology_graph.py)用于历史对照。当前高层训练从 `offline_rl/highlevel_*.py` 进入，拓扑使用 `topology_graph.py`。共享依赖见[架构与维护说明](docs/ARCHITECTURE.md)。

相关文档 · [探索策略](docs/EXPLORATION_POLICY.md) · [探索质量与性能](docs/EXPLORATION_QUALITY.md) · [早期方案实现](docs/PROPOSAL_UPDATE.md)
