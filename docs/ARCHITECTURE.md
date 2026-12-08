# 架构与维护边界

## 在线信息流

1. `Maze2D` 保存仿真真值；`RaySensor` 调用环境射线接口获得机器人附近观测。
2. `OccupancyGrid` 更新已观测格，未知格保持未知。候选评估在该地图上预测射线收益。
3. `FrontierDetector` 聚类边界并生成已知自由空间内的观测位置，不把聚类几何中心直接当成机器人命令。
4. `exploration_tour.py` 实现巡回选择；`comparison_policy.py` 提供共用候选的比较接口。
5. `AStar` 限制可通过格，检查圆形足迹及运动线段；机器人只执行验证后的移动。
6. `demo.py` 审计探索是否仍有收益，管理 `explore / goal_search / navigate / return`。Stage 与此状态机分离。

拓扑来自当前观测地图，提取骨架节点/连边；没有房间语义识别。Stage 使用在线结构及探索趋势规则，不是训练得到的聚类器。

## 学习入口

`highlevel_collect` → `highlevel_adapter` → `highlevel_train` → `highlevel_evaluate`。
22 维全局摘要、最多 32 个候选的 16 维特征及 mask 输入集合网络。
IQL 使用双 Q、expectile V 和优势加权策略，持续多步的候选任务按实际持续时间折扣。
评测用相同安全执行器，不能把其成功全部归因于神经网络。

## 为什么保留部分旧文件

| 文件 | 保留原因 |
|---|---|
| `legacy_topology_graph.py` | 当前 `topology_graph.py` 仍导入兼容符号；历史图回归测试也使用它 |
| `offline_rl/evaluate.py`, `data.py` | 旧连续动作实现，但当前高层采集仍引用评分/划分工具 |
| `offline_rl/iql.py`, `train.py`, `collect.py`, `evaluate_checkpoint.py` | 保存旧连续位移实验和对应测试；当前主入口使用 `highlevel_` 系列 |
| `generate_dataset.py`, `planner.py`, `topology.py`, `check_dataset.py`, `utils.py` | 早期脚本或兼容辅助；不要作为当前正式采集入口 |
| `tests/fixtures/topology_before.py` | 历史优化前的冻结对照，仅用于测试 |

旧采集脚本没有在本次重新验证为当前正式采集流程。后续若删除，应先抽取共享工具并运行回归测试，不能直接按文件名删除。

## 改动定位

- 低收益回头路：`exploration_tour.py` 与 `frontier.py`。
- 结束后不去终点：`demo.py` 完成审计和目标搜索分支。
- 擦墙/路径折线：`astar.py` 足迹检查和平滑；不能放宽未知格通行条件。
- 奖励与持续时间：`highlevel_adapter.py` 和 `dataset.py`。
- 新特征：同步更新 `FEATURE_SPEC`、数据合同和模型测试；旧 checkpoint 不自动兼容。
- 显示卡顿：`runtime_metrics.py`、`viewer_3d.py`，先分离计算时间与动画时间。
