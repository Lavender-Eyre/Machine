# 按开题报告补齐探索系统（2026-10-17）

## 保留的使用方式

在 WSL 的 `antmaze` 环境和 `exploration_2d` 目录执行 `python demo.py`。
仍先在空白窗口选终点，使用局部雷达建立未知地图，探索后前往可达终点；不可达时返回起点。
三维最终画面保持到手动关闭。默认仍使用 `tour`，没有加入人工途径点。

## 修改内容

- `topology_graph.py`：已知自由空间骨架、端点/交叉点/闭环、度 2 链压缩、持久节点 ID 和边增删记录。边是抽象连接，实际弯曲几何保存在 `edge_paths`。节点数量不变不再等同于结构不变。
- `stage.py`：删除终点距离判据。以新增观测、当前地图版本的全局收益审计、拓扑变化和稳定窗口判断阶段；使用滞回，发现新结构可以回退。默认稳定窗口 50 步。阶段标签和任务完成状态独立，短任务可能在尚未满足 Stage 3 窗口时已经到达终点，不会因此原地等待。
- `demo.py`：完成判据只对被审计的地图版本有效；补扫不能保留过期完成判据。终点导航途中发现新的有价值区域时恢复探索。区分成功、预算耗尽、无进展和返回原因。连续 12 步无运动且无新观测时明确报告失败，避免无限空转。
- `frontier.py` / `comparison_policy.py`：保留 tour/legacy；增加 `nearest`（S1）、`gain`（S2）、`balanced`（S3），三者共用候选点、遮挡预测、A* 和残留处理。S3 为固定尺度归一化的 信息增益 − 距离 − 风险 − 有限历史重复惩罚。默认参数是预设值，未宣称已通过验证集调优。
- `astar.py`：圆形机器人半径和安全余量，未知/障碍膨胀，连续运动扫掠检查。保持四邻域最优 A*，已知自由空间直线捷径。默认物理半径 0.2 格、余量 0.05 格；显示标记仍是强调可见性的图标，不代表碰撞体尺寸。
- `coverage_benchmark.py`：离线参考路线使用相同的半径与余量。覆盖分母仍为原始起点连通自由区域，不因机器人变大而缩小。无法覆盖或无法到达时明确输出不可比较，不编造最优值。
- `dataset.py`：兼容原有五元组字典列表，附加 episode/seed/policy/step、terminal、timeout、truncated、失败原因、拓扑元信息和固定种子分组。保存 `.metadata.json` 配置及实测指标；在离线参考计算之前保存轨迹，之后只刷新指标。
- `proposal_experiments.py`：相同种子批量对照、保留失败回合、离线真实可达自由覆盖、达到相同覆盖所需路程、单位路程信息收益、耗时和配对区间统计。

## 可复现命令

```bash
python demo.py
python demo.py --headless --auto-goal --seed 7 --no-coverage-benchmark --output runs/seed7/dataset.pkl
python demo.py --exploration-policy balanced
python demo.py --robot-radius 0.2 --safety-margin 0.05
python demo.py --complete-coverage
python proposal_experiments.py --output runs/policy_comparison.json --sizes 40 60 80 --seeds 7 8 9 --policies nearest gain balanced tour
```

对照策略参数：`--policy-weights 1 .35 .2 .25`、`--normalization-scales 64 40 1 1`、`--history-window 200`。
不提供实验种子时，实验脚本默认每种地图规模使用 30 个固定种子；正式研究仍应另定验证/测试种子清单、调优后冻结配置，并按复杂度分组。

## 解释边界

普通 coverage 是包含墙体的已知格比例；reachable-free coverage 是运行结束后独立计算的可达自由区域观测率。真实地图不会反馈给在线导航或阶段判定。
小未知残留默认允许忽略，可用 `--complete-coverage` 强制收尾。参考路线通常是近似可行解，不应一概称为理论最优。
三维视图是二维信念地图的展示，机器人使用理想仿真位姿，没有新增 SLAM、动力学控制或离线强化学习训练。

本轮验证原始数据、完整测试日志和三维截图见 `proposal_checks/`；正式论文的每组至少 30 种子、大中小地图及完整消融仍需单独完成，不能把本轮回归当作该实验已经完成。
