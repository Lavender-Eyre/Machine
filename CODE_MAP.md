> 提交整理版：测试已集中到 `tests/`；源码行号对应整理时快照。完整源码索引见 `docs/source_manifest.json`。

# 未知迷宫探索项目代码导读

核对日期为 2026 年 12 月 7 日。项目目录为 `<PROJECT_ROOT>`。本文按当前 WSL 源码的职责组织文件，供 VS Code 阅读、课题汇报和后续修改使用。源文件保持现有目录组织，下面的链接可直接打开对应文件。

## 先看当前入口

从 [demo.py](demo.py) 的 `run()` 阅读完整流程。命令行参数位于文件末尾。

- 默认规则策略为 `tour`，负责多个观测位置的访问顺序。
- `--exploration-policy nearest/gain/balanced` 切换共享候选上的比较策略。
- `--highlevel-checkpoint` 加载学习模型，经 `HighLevelSelector` 接管候选排序，使用 Balanced 分支的共同候选生成器。
- 高层学习的采集、训练、测试入口位于 `offline_rl/highlevel_*.py`。
- 当前演示默认静态环境。默认允许跳过小残留并启用额外局部密集扫描。高层正式采集使用严格覆盖、残留阈值 0、关闭额外扫描。比较数据时应查看运行配置。

## 主流程和调用关系

```text
demo.py / run()
  ├─ maze_env.py                  生成环境、提供局部射线查询
  ├─ sensor.py                   从当前位置扫描
  ├─ mapping.py                  更新已知占据栅格
  ├─ frontier.py                 检测未知边界、维护探索历史和残留区域
  │    ├─ exploration_tour.py     默认规则路线：多观测位置联合排序
  │    └─ comparison_policy.py    nearest / gain / balanced 共同候选
  │         └─ offline_rl/highlevel_adapter.py    可选的学习排序接入
  │              └─ offline_rl/highlevel_model.py    BC / IQL
  ├─ astar.py → robot.py          安全路径、直线简化和实际位置更新
  ├─ topology_graph.py            自由空间骨架与结构变化
  ├─ stage.py                    探索阶段标签
  ├─ state.py → dataset.py        逐步状态、动作和奖励记录
  ├─ visual_history.py → viewer_3d.py / visual_dashboard.py
  │                              三维显示、分析和回放
  └─ coverage_benchmark.py        结束后计算全图覆盖参考路线
```

主循环持续进行“扫描—更新地图—检查当前任务—必要时重新选择—移动—再次扫描”。拓扑与 Stage 在地图更新时参与结构描述和阶段记录。任务模式由 `demo.py` 管理。

## 技术与文件对应

| 技术 | 当前文件 | 主要类或函数 | 负责什么 |
|---|---|---|---|
| 随机未知环境 | [maze_env.py](maze_env.py) | `Maze2D.generate_map`、`sample_distant_goal` | 房间分割、门洞、内部墙体、连通性处理和较远起终点采样 |
| 手选终点与任务控制 | [demo.py](demo.py) | `select_goal`、`goal_unreachable_reason`、`run` | 空白窗口选终点、在线验证、探索结束、目标导航和返航 |
| 局部射线感知 | [sensor.py](sensor.py)、[maze_env.py](maze_env.py) | `RaySensor.scan`、`Maze2D.raycast` | 局部射线遇障碍停止，返回观测；额外扫描使用交错方向 |
| 占据栅格建图 | [mapping.py](mapping.py) | `OccupancyGrid.update` | 保存未知 -1、自由 0、障碍 1，更新观测次数、时间、变化和置信度 |
| Frontier 检测与聚类 | [frontier.py](frontier.py) | `FrontierDetector.detect` | 找到 8 邻域含未知格的自由格，并聚合相邻边界 |
| 观测收益预测 | [frontier.py](frontier.py) | `predicted_observations`、`relevant_observations`、`information_gain` | 在当前观测地图上预测可见未知格；已知墙产生遮挡 |
| 残留过滤与窄入口保护 | [frontier.py](frontier.py) | `residual_observations`、`is_residual_target` | 识别小未知连通域，保留大未知域入口和潜在连通桥 |
| 已访问与失败目标记忆 | [frontier.py](frontier.py) | `record_motion`、`mark_reached`、`mark_failed` | 记录经过区域、访问视角与失败候选，地图变化后允许重新检查 |
| 多观测位置访问顺序 | [exploration_tour.py](exploration_tour.py) | `select_coverage_tour`、`order_views` | 已知自由空间距离、重复路径代价、边际新增信息、插入排序、2-opt 和终点末端约束 |
| 规则基线与学习共同候选 | [comparison_policy.py](comparison_policy.py) | `PolicyConfig`、`select_comparison_viewpoint`、`rank_candidates` | 生成可达观测候选，计算收益、距离、风险和重访特征，执行规则或学习排序 |
| A* 栅格搜索 | [astar.py](astar.py) | `AStar.search`、`traversable_mask` | 在确认自由且满足足迹要求的栅格上做四连通搜索 |
| 连续路径安全和简化 | [astar.py](astar.py) | `motion_is_free`、`path_is_free`、`smooth_path`、`shortcut_path` | 检查圆盘机器人扫掠范围，去掉安全直线上多余转折 |
| 机器人位置更新 | [robot.py](robot.py)、[demo.py](demo.py) | `Robot.move_to`、`run` 中移动分支 | 按连续坐标移动，短剩余段精确对齐，累计接受位移长度 |
| 拓扑结构理解 | [topology_graph.py](topology_graph.py) | `CellGraph.build`、`_thin`、`_compress`、`_match_nodes` | 自由空间骨架细化，提取端点、交叉点和边，匹配持续节点编号 |
| Stage 阶段标签 | [stage.py](stage.py) | `StageDetector.update` | 根据新增信息、Frontier 和拓扑变化窗口，用规则及迟滞更新阶段 |
| 逐步离线数据 | [state.py](state.py)、[dataset.py](dataset.py) | `get_state`、`OfflineDataset.add/finalize/save` | 保存状态、接受的移动方向、奖励、下一状态和动作发生时的 Stage |
| 性能统计 | [runtime_metrics.py](runtime_metrics.py) | `RuntimeMetrics.call/record/summary` | 分别统计扫描、建图、候选选择、路径处理和绘制等开销 |
| 覆盖路线对照 | [coverage_benchmark.py](coverage_benchmark.py) | `CoverageBenchmark.calculate`、`print_benchmark` | 回合结束后按完整地图构建雷达覆盖参考路线，输出长度和可比性 |

Frontier 表示需要继续观察的边界；导航目标是自动生成的安全观测位置。当前主流程没有人工 waypoint 列表。

## 三个容易混淆的控制概念

### 任务模式

`demo.py` 中的 `mode` 有四个值。

| 值 | 行为 | 主要转移 |
|---|---|---|
| `explore` | 选择观测位置、更新地图 | 全局观测位置审计结束后转 `goal_search`；按条件返航 |
| `goal_search` | 尝试寻找安全终点路径，并在必要时继续获取观测 | 找到路径转 `navigate`；观测位置耗尽且仍无安全终点路径时返航 |
| `navigate` | 沿已知自由路径前往终点 | 新扫描发现有用区域时可重新进入 `explore`；路径失效时重新搜索 |
| `return` | 沿安全路径返回起点 | 到达返回点或报告无法安全返航 |

`status` 保存回合结果，例如 `goal_reached`、`returned_to_start`、`step_limit`、`no_progress`。`stage.py` 产生的 Stage 则描述探索过程，供记录和模型特征使用。Stage 3 单独出现不会触发到达成功。

### 规则选点与学习选点

`FrontierDetector.select_viewpoint()` 根据策略分支调用 `exploration_tour.py` 或 `comparison_policy.py`。后一分支中，`decision_policy.select()` 返回候选索引。选中候选继续接受路径简化与安全检查。

Tour 会规划多个观测位置的访问顺序，再执行当前一段。高层模型对共同候选集合输出排序。当前正式学习实验的规则对照是 Balanced，评价 Tour 时需要同时核对候选、感知和完成条件。

### 在线观测与事后真值

规划器接收 `mapping.grid`。环境内部使用真实地图生成传感器观测。真实可达自由区域覆盖率由评测程序事后计算，完整地图参考路线也在回合结束后计算。

界面 `coverage` 是已知格数占全网格比例，包含墙体。实验的 `reachable_free_coverage` 是已观测可达自由区域的比例。参考路线可能是近似结果，是否有最优性证明要查看基准输出状态。

## 当前高层离线学习代码

| 文件 | 技术职责 | 读代码时关注 |
|---|---|---|
| [offline_rl/highlevel_adapter.py](offline_rl/highlevel_adapter.py) | 共同候选采样、特征编码、模型接入和高层转移记录 | `spatial_shortlist`、`encode_candidates`、`HighLevelSelector.select/observe_transition/end_episode` |
| [offline_rl/highlevel_model.py](offline_rl/highlevel_model.py) | 集合编码、掩码分类策略、BC 和 IQL | `SetEncoder`、`MaskedActor`、`TwinQ`、`SetValue`、`IQL.update` |
| [offline_rl/highlevel_collect.py](offline_rl/highlevel_collect.py) | 批量采集高层动作和闭环轨迹 | `run_episode` 调用 `demo.run`，随后计算真实覆盖评测数据 |
| [offline_rl/highlevel_train.py](offline_rl/highlevel_train.py) | 数据合同校验和训练入口 | `load_dataset` 检查划分、动作掩码、持续时间、折扣及终止标记 |
| [offline_rl/highlevel_evaluate.py](offline_rl/highlevel_evaluate.py) | 在相同保留地图上测试学习与基线 | `aggregate`、`summarize`、`main` |
| [offline_rl/highlevel_report.py](offline_rl/highlevel_report.py) | 生成训练和闭环结果图表 | `build_report`、成功数、配对路径比和固定地图轨迹 |
| [offline_rl/HIGHLEVEL_README.md](offline_rl/HIGHLEVEL_README.md) | 当前训练协议、执行命令和已有结果 | 阅读训练与评测时先核对这份说明 |

模型输入由 22 维全局摘要、最多 32 个候选的 16 维特征和候选掩码组成。集合编码对候选共享网络，再聚合平均和最大特征。学习输出为有效候选索引。

一个高层动作持续从选定观测位置到下一次有效选点，可包含多个控制步。适配器按真实持续时间聚合奖励并使用 `gamma ** duration`。最后一次探索选择还承担其后的终点导航收益和代价。

逐步数据中的 `state.py` 会保存包含完整观测栅格的状态向量；当前高层网络使用适配器提取的候选与全局摘要。两种状态表示用于不同层次。

## 可视化和回放代码

| 文件 | 作用 |
|---|---|
| [viewer_3d.py](viewer_3d.py) | `Maze3DViewer` 负责 MuJoCo 场景、墙体、相机、机器人显示、平滑动画和结束后保持窗口；`replay_session` 读取回放 |
| [visual_history.py](visual_history.py) | `HistoryFrame` 和 `ExplorationHistory` 保存每帧地图、位置、朝向、扫描、当前计划、Stage 和累计路程 |
| [visual_dashboard.py](visual_dashboard.py) | `ExplorationDashboard` 提供二维面板、覆盖曲线、热力图、时间滑块、倍速、逐帧、时间区间与格子记录查询 |
| [visual_metrics.py](visual_metrics.py) | `ReplayAnalysis` 计算访问新鲜度、Stage 切换、区间汇总和路径对照 |
| [robot_camera.py](robot_camera.py) | 机器人视角小窗布局和画面装饰；实际相机渲染在 `viewer_3d.py` |
| [visual_style.py](visual_style.py) | 墙面纹理、轨迹分段和渐变颜色 |
| [render_validation.py](render_validation.py) | 从保存的回放记录生成检查画面 |
| [THREE_D_VIEW.md](THREE_D_VIEW.md) | 三维运行、操作和回放使用说明 |

当前三维视图由已观测的二维地图生成。地图置信度表示观测积累，位姿由模拟坐标给出。动态墙和移动障碍接口仍在 `maze_env.py`，当前 `demo.run()` 初始化关闭了这些动态选项。

## 旧版文件和兼容依赖

| 文件或目录 | 当前位置和用途 |
|---|---|
| [generate_dataset.py](generate_dataset.py) | 早期直接选择 Frontier 的采集脚本，使用 `planner.py` 和 `topology.py`；当前高层数据采集入口是 `highlevel_collect.py` |
| [planner.py](planner.py) | 早期按机器人距离和终点距离选择 Frontier；当前 `demo.py` 没有导入它 |
| [topology.py](topology.py) | 早期自由区域图，供旧采集脚本使用；当前主流程使用 `topology_graph.CellGraph` |
| [legacy_topology_graph.py](legacy_topology_graph.py) | 旧图实现仍被当前 `topology_graph.py` 导入为兼容符号，整理时应保留该依赖 |
| [utils.py](utils.py) | 简单覆盖率工具，旧采集脚本仍引用 |
| [check_dataset.py](check_dataset.py) | 简单的旧数据查看脚本，运行前应查看其固定文件路径 |
| [offline_rl/collect.py](offline_rl/collect.py)、[data.py](offline_rl/data.py)、[iql.py](offline_rl/iql.py)、[train.py](offline_rl/train.py)、[evaluate_checkpoint.py](offline_rl/evaluate_checkpoint.py) | 早期连续移动动作的离线学习管线，模型与当前候选索引模型分属两套合同 |
| [offline_rl/evaluate.py](offline_rl/evaluate.py) | 保存旧动作评测流程；其中 `_reachable_free_for_scoring` 仍被当前高层采集用于事后评分 |
| [offline_rl/README.md](offline_rl/README.md) | 早期连续动作学习说明，当前选点学习以 `HIGHLEVEL_README.md` 为准 |
| `*.before_*`、`backup_*`、`exploration_quality_before/`、`*.save` | 历史修改备份，可用于版本对照 |
| `runs/*/source_snapshot`、`source_backup` | 特定实验使用的源代码快照，用于解释当时结果 |
| `__pycache__/` | Python 自动生成的字节码缓存 |

旧版入口的兼容性应在使用前单独检查。例如当前 `detect()` 返回聚类数组，而早期 `planner.py` 直接把每项作为单个点计算目标。保留历史文件有助于复核演变过程。

## 实验和数据文件

| 位置 | 内容及用途 |
|---|---|
| [proposal_experiments.py](proposal_experiments.py) | 规则基线及开题方案相关实验编排和汇总 |
| runs/hierarchical_20261017/data/manifest.json (`runs/hierarchical_20261017/data/manifest.json`，原工程产物，未打包) | 当前高层学习采集地图、行为、划分和轨迹清单 |
| runs/hierarchical_20261017/models/ (`runs/hierarchical_20261017/models/`，原工程产物，未打包) | BC/IQL 模型、训练配置、日志和数据审计 |
| runs/hierarchical_20261017/evaluation/evaluation.json (`runs/hierarchical_20261017/evaluation/evaluation.json`，原工程产物，未打包) | 正式闭环评测汇总 |
| runs/hierarchical_20261017/evaluation/episodes/ (`runs/hierarchical_20261017/evaluation/episodes/`，原工程产物，未打包) | 每张地图的日志、指标和轨迹数组 |
| runs/hierarchical_20261017/report/REPORT.html (`runs/hierarchical_20261017/report/REPORT.html`，原工程产物，未打包) | 已生成的高层学习图表报告 |
| runs/offline_pilot_20261017/ (`runs/offline_pilot_20261017/`，原工程产物，未打包) | 早期连续动作学习实验 |
| `viewpoint_dataset.pkl`、同名 `.metadata.json`、`.replay.npz` | 单次演示数据、配置元数据与回放；重新运行默认输出可能替换这些文件 |
| `exploration_tour_comparison.json`、`residual_skip_validation.json`、`quality_checks/` | 各次规则或残留处理验证记录，解释结果时应同时查看对应配置 |

## 按问题定位修改位置

| 想检查或改进的问题 | 先看哪里 | 验证重点 |
|---|---|---|
| 为少量未知信息长距离折返 | `exploration_tour.py`、`frontier.py` | 沿途收益、边际新增、额外绕行与窄入口保留 |
| 地图已经看完却继续探索 | `demo.py` 的全局审计与 `goal_search` 转移 | 审计所用地图、目标路径、延后候选和完成原因 |
| 路线折线多、擦墙或同格不动 | `astar.py`、`robot.py`、`demo.py` 移动分支 | 连续段扫掠安全、路径简化和最终位置对齐 |
| 学习候选或特征不合理 | `comparison_policy.py`、`highlevel_adapter.py` | 候选相同、输入仅来自在线观测、掩码正确 |
| IQL 效果不如规则 | `highlevel_model.py`、采集与训练脚本 | 数据覆盖、持续时间折扣、分段路程和独立测试 |
| Stage 或拓扑是否有效 | `stage.py`、`topology_graph.py`、`highlevel_adapter.py` | 单独删除对应模型特征并重新训练比较 |
| 中后期计算慢 | `runtime_metrics.py`、`demo.py`、收益和骨架计算 | 先查看分模块耗时，再决定缓存或局部更新 |
| 三维小窗、速度和回放 | `viewer_3d.py`、`visual_dashboard.py`、`robot_camera.py` | 显示帧与记录位置、朝向、历史地图一致 |

建议阅读顺序为 `demo.py` → `sensor.py` / `mapping.py` → `frontier.py` → `exploration_tour.py` / `comparison_policy.py` → `astar.py` → `topology_graph.py` / `stage.py` → `offline_rl/highlevel_adapter.py` → `offline_rl/highlevel_model.py`。

后面的函数行号和测试清单由本次实际源码提取，代码改动后行号可能变化。此导读记录静态文件对应关系，测试清单表示验证入口。


## 主流程快速定位

| 文件行号 | 阅读内容 |
|---|---|
| [demo.py](demo.py) 第 115 行 | 初始化及完整运行流程 |
| [demo.py](demo.py) 第 242 行 | Frontier、拓扑、覆盖与 Stage 更新 |
| [demo.py](demo.py) 第 283 行 | 规则或学习选择接口 |
| [demo.py](demo.py) 第 298 行 | 返航路线和返回状态 |
| [demo.py](demo.py) 第 406 行 | 途中检查当前观测目标是否仍有价值 |
| [demo.py](demo.py) 第 432 行 | 重选观测位置、延后候选和全局完成审计 |
| [demo.py](demo.py) 第 485 行 | 完成探索后的模式切换 |
| [demo.py](demo.py) 第 500 行 | 终点安全路径查询 |
| [demo.py](demo.py) 第 524 行 | 连续安全移动和路线简化 |
| [demo.py](demo.py) 第 564 行 | 终点途中发现新区域后恢复探索 |
| [demo.py](demo.py) 第 601 行 | 逐步数据记录 |
| [demo.py](demo.py) 第 699 行 | 结束后的真地图参考评测 |
| [demo.py](demo.py) 第 773 行 | 高层模型命令行开关 |

## 当前生产文件函数索引

在 VS Code 打开对应文件后，可用 `Ctrl+G` 输入行号，或用 `Ctrl+Shift+O` 查找符号。以下为当前主流程及相关分析工具的入口。

| 文件 | 类或函数及起始行号 |
|---|---|
| [astar.py](astar.py) | `AStar` 10；`AStar.clearance` 24；`AStar.line_is_free` 28；`AStar.motion_is_free` 88；`AStar.traversable_mask` 93；`AStar.path_length` 123；`AStar.smooth_path` 127；`AStar.path_is_free` 155；`AStar.shortcut_path` 164；`AStar.heuristic` 173；`AStar.cell` 177；`AStar.get_neighbors` 180；`AStar.search` 190；`AStar.search_dynamic` 230 |
| [comparison_policy.py](comparison_policy.py) | `PolicyConfig` 14；`PolicyConfig.normalized` 25；`PolicyConfig.score` 29；`rank_candidates` 35；`select_comparison_viewpoint` 89 |
| [coverage_benchmark.py](coverage_benchmark.py) | `CoverageBenchmark` 26；`CoverageBenchmark.scan_bits` 95；`CoverageBenchmark.tree` 113；`CoverageBenchmark.node_path` 118；`CoverageBenchmark.route_bits` 128；`CoverageBenchmark.greedy_cover` 134；`CoverageBenchmark.expand` 172；`CoverageBenchmark.continuous_route` 178；`CoverageBenchmark.exact_grid_search` 189；`CoverageBenchmark.calculate` 231；`print_benchmark` 317 |
| [dataset.py](dataset.py) | `split_for_seed` 11；`OfflineDataset` 27；`OfflineDataset.add` 36；`OfflineDataset.finalize` 47；`OfflineDataset.save` 63；`OfflineDataset.save_metadata` 72 |
| [demo.py](demo.py) | `select_goal` 21；`goal_unreachable_reason` 85；`run` 115 |
| [exploration_tour.py](exploration_tour.py) | `geodesic_matrix` 36；`geodesic_cost_maps` 49；`order_views` 86；`select_coverage_tour` 148 |
| [frontier.py](frontier.py) | `FrontierDetector` 6；`FrontierDetector.route_worthwhile` 66；`FrontierDetector.detect` 75；`FrontierDetector.path_distances` 128；`FrontierDetector.information_gain` 157；`FrontierDetector.residual_observations` 160；`FrontierDetector.is_residual_target` 209；`FrontierDetector.relevant_observations` 212；`FrontierDetector.predicted_observations` 228；`FrontierDetector.structural_gain` 267；`FrontierDetector.mark_reached` 283；`FrontierDetector.record_motion` 294；`FrontierDetector.mark_failed` 305；`FrontierDetector.clear_failed` 308；`FrontierDetector.set_dynamic_changes` 312；`FrontierDetector.select_viewpoint` 316 |
| [mapping.py](mapping.py) | `OccupancyGrid` 4；`OccupancyGrid.update` 27；`OccupancyGrid.dynamic_mask` 59；`OccupancyGrid.stale_mask` 65 |
| [maze_env.py](maze_env.py) | `Maze2D` 12；`Maze2D.generate_map` 126；`Maze2D.random_free` 238；`Maze2D.sample_distant_goal` 243；`Maze2D.is_dynamic_occupied` 323；`Maze2D.is_occupied` 328；`Maze2D.update_dynamic` 333；`Maze2D.is_occupied_static` 388；`Maze2D.raycast` 393；`Maze2D.reset` 414；`Maze2D.render` 423 |
| [proposal_experiments.py](proposal_experiments.py) | `summarize` 16；`main` 46 |
| [render_validation.py](render_validation.py) | `main` 11 |
| [robot.py](robot.py) | `Robot` 4；`Robot.move_to` 14 |
| [robot_camera.py](robot_camera.py) | `inset_layout` 32；`decorate_robot_view` 85 |
| [runtime_metrics.py](runtime_metrics.py) | `RuntimeMetrics` 7；`RuntimeMetrics.record` 11；`RuntimeMetrics.call` 14；`RuntimeMetrics.summary` 21；`RuntimeMetrics.print_summary` 31 |
| [sensor.py](sensor.py) | `RaySensor` 4；`RaySensor.detail_directions` 24；`RaySensor.scan` 28 |
| [stage.py](stage.py) | `StageDetector` 7；`StageDetector.update` 32 |
| [state.py](state.py) | `get_state` 4 |
| [topology_graph.py](topology_graph.py) | `CellGraph` 14；`CellGraph.build` 258；`CellGraph.detect_keypoints` 288；`CellGraph.is_free` 293；`CellGraph.neighbor_count` 297；`CellGraph.filter_nodes` 301；`CellGraph.build_edges` 321 |
| [viewer_3d.py](viewer_3d.py) | `merged_rectangles` 18；`compact_trajectory` 40；`motion_frames` 60；`hud_dimensions` 99；`Maze3DViewer` 107；`Maze3DViewer.is_running` 302；`Maze3DViewer.attach_history` 310；`Maze3DViewer.set_frame` 318；`Maze3DViewer.render` 630；`Maze3DViewer.save_image` 808；`Maze3DViewer.wait_until_closed` 823；`Maze3DViewer.close` 834；`replay_session` 845 |
| [visual_dashboard.py](visual_dashboard.py) | `render_hud` 60；`ExplorationDashboard` 167；`ExplorationDashboard.robot_view_enabled` 366；`ExplorationDashboard.robot_view_enabled` 371；`ExplorationDashboard.follow_robot` 381；`ExplorationDashboard.follow_robot` 386；`ExplorationDashboard.select_range` 409；`ExplorationDashboard.inspect_cell` 568；`ExplorationDashboard.update` 649；`ExplorationDashboard.poll` 725；`ExplorationDashboard.close` 750 |
| [visual_history.py](visual_history.py) | `HistoryFrame` 18；`ExplorationHistory` 171；`ExplorationHistory.append` 199；`ExplorationHistory.set_analysis` 262；`ExplorationHistory.trajectory` 271；`ExplorationHistory.save` 284；`ExplorationHistory.load` 348 |
| [visual_metrics.py](visual_metrics.py) | `ReplayAnalysis` 50；`ReplayAnalysis.freshness` 101；`ReplayAnalysis.stage_changes` 128；`ReplayAnalysis.range_summary` 134；`ReplayAnalysis.path_comparison` 187 |
| [visual_style.py](visual_style.py) | `texture_pixels` 5；`trail_segments` 43；`trail_color` 66 |
| [offline_rl/highlevel_adapter.py](offline_rl/highlevel_adapter.py) | `spatial_shortlist` 30；`encode_candidates` 45；`HighLevelSelector` 82；`HighLevelSelector.from_checkpoint` 105；`HighLevelSelector.begin_episode` 119；`HighLevelSelector.update_context` 129；`HighLevelSelector.select` 132；`HighLevelSelector.observe_transition` 160；`HighLevelSelector.end_episode` 167；`HighLevelSelector.save` 213 |
| [offline_rl/highlevel_collect.py](offline_rl/highlevel_collect.py) | `write_json` 20；`run_episode` 27；`choose_seeds` 103；`main` 116 |
| [offline_rl/highlevel_evaluate.py](offline_rl/highlevel_evaluate.py) | `aggregate` 14；`summarize` 27；`main` 44 |
| [offline_rl/highlevel_model.py](offline_rl/highlevel_model.py) | `expectile_loss` 27；`bellman_target` 33；`SetEncoder` 43；`SetEncoder.forward` 49；`CandidateScorer` 60；`CandidateScorer.forward` 66；`MaskedActor` 73；`MaskedActor.forward` 74；`SetValue` 78；`SetValue.forward` 84；`TwinQ` 89；`TwinQ.forward` 95；`_API` 101；`_API.act` 161；`BC` 188；`BC.update` 197；`BC.evaluate_batch` 206；`BC.state_dict` 211；`BC.load_state_dict` 216；`IQL` 225；`IQL.update` 253；`IQL.evaluate_batch` 281；`IQL.state_dict` 296；`IQL.load_state_dict` 303 |
| [offline_rl/highlevel_report.py](offline_rl/highlevel_report.py) | `escape` 29；`number` 33；`load_json` 42；`load_jsonl` 58；`finite_mean` 76；`training_figure` 106；`success_figure` 121；`path_figure` 144；`example_seed` 171；`trajectory_figure` 181；`table` 229；`build_report` 236；`main` 410 |
| [offline_rl/highlevel_train.py](offline_rl/highlevel_train.py) | `save_json` 30；`load_dataset` 40；`main` 190 |

## 按文件查找已有测试

下表统计源码中以 `test_` 开头的方法数量，测试是否通过以实际运行结果为准。

| 测试文件 | 对应技术 | 测试方法数 |
|---|---|---:|
| [test_3d_demo.py](tests/test_3d_demo.py) | 三维主入口、关闭窗口、取消目标选择及二维三维轨迹一致性 | 5 |
| [test_camera_controls.py](tests/test_camera_controls.py) | 相机平移、显示速度和小地图尺寸 | 3 |
| [test_comparison_policy.py](tests/test_comparison_policy.py) | 共同候选、收益与风险、同格移动及安全检查 | 10 |
| [test_completion_certificate.py](tests/test_completion_certificate.py) | 完成审计、密集扫描、新区域重开探索与预算区分 | 4 |
| [test_coverage_benchmark.py](tests/test_coverage_benchmark.py) | 参考覆盖路线、离散求解、边界与长度比有效性 | 8 |
| [test_coverage_footprint.py](tests/test_coverage_footprint.py) | 参考路线的机器人足迹与观测可覆盖性 | 6 |
| [test_detail_integration.py](tests/test_detail_integration.py) | 额外扫描与主循环、数据记录和回放集成 | 5 |
| [test_detail_scan.py](tests/test_detail_scan.py) | 局部密集射线、遮挡和观测去重 | 5 |
| [test_display_performance.py](tests/test_display_performance.py) | 显示缓存、动画预算和面板刷新 | 5 |
| [test_exploration_tour.py](tests/test_exploration_tour.py) | Tour 安全选点、终点末端约束和完整覆盖 | 6 |
| [test_highlevel_hooks.py](tests/test_highlevel_hooks.py) | 学习接入主循环、候选索引和动作奖励记录 | 6 |
| [test_invalid_goal_exploration.py](tests/test_invalid_goal_exploration.py) | 无效终点的继续探索与安全返航 | 4 |
| [test_proposal_dataset.py](tests/test_proposal_dataset.py) | 逐步数据合同、终止截断和按地图划分 | 5 |
| [test_proposal_structure.py](tests/test_proposal_structure.py) | 骨架结构与阶段规则 | 25 |
| [test_robot_camera.py](tests/test_robot_camera.py) | 机器人视角小窗布局和装饰 | 9 |
| [test_robot_eye.py](tests/test_robot_eye.py) | 机器人视角渲染及已知地图显示 | 3 |
| [test_robot_footprint.py](tests/test_robot_footprint.py) | 运动扫掠、机器人半径与障碍安全 | 12 |
| [test_runtime_metrics.py](tests/test_runtime_metrics.py) | 运行耗时统计 | 3 |
| [test_skip_residuals.py](tests/test_skip_residuals.py) | 小残留处理与重要未知区域保留 | 9 |
| [test_smooth_motion.py](tests/test_smooth_motion.py) | 平滑显示与插值 | 7 |
| [test_topology_incremental.py](tests/test_topology_incremental.py) | 拓扑缓存、持续节点和结构变化 | 7 |
| [test_tour_efficiency.py](tests/test_tour_efficiency.py) | 观测巡游与路线效率约束 | 6 |
| [test_viewer_3d.py](tests/test_viewer_3d.py) | 三维场景与显示组件 | 6 |
| [test_visual_dashboard.py](tests/test_visual_dashboard.py) | 分析面板和交互 | 28 |
| [test_visual_history.py](tests/test_visual_history.py) | 历史帧保存、加载与数据校验 | 12 |
| [test_visual_metadata.py](tests/test_visual_metadata.py) | 回放元数据和仿真记录一致性 | 8 |
| [test_visual_metrics.py](tests/test_visual_metrics.py) | 新鲜度、阶段变化和参考路径指标 | 13 |
| [test_visual_replay.py](tests/test_visual_replay.py) | 历史位置朝向、地图和眼窗同步，播放与逐帧行为 | 16 |
| [offline_rl/test_data.py](tests/test_data.py) | 早期连续动作数据合同 | 10 |
| [offline_rl/test_highlevel_adapter.py](tests/test_highlevel_adapter.py) | 候选采样、特征与持续动作奖励归属 | 14 |
| [offline_rl/test_highlevel_data.py](tests/test_highlevel_data.py) | 高层数据划分、掩码、持续时间及文件一致性 | 11 |
| [offline_rl/test_highlevel_model.py](tests/test_highlevel_model.py) | 集合模型、BC/IQL 更新与保存恢复 | 13 |
| [offline_rl/test_iql.py](tests/test_iql.py) | 早期连续动作 BC/IQL 模型 | 11 |

## 已有专题说明

- [探索策略与操作](EXPLORATION_POLICY.md)
- [探索质量和性能相关修改](EXPLORATION_QUALITY.md)
- [开题方案相关实现](PROPOSAL_UPDATE.md)
- [三维显示和回放](THREE_D_VIEW.md)
- [当前高层学习与评测](offline_rl/HIGHLEVEL_README.md)
