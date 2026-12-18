# 离线学习如何选择下一个观测位置

机器人每次扫描后更新地图，从已知自由区中筛出能安全抵达、又有机会看到未知区域的位置。BC 和 IQL 在这些位置中选一个，A* 规划路线，执行器逐段检查机器人足迹。两种策略共用建图、候选生成、路径规划和任务结束判断，实验比较的是**观测位置的选择顺序**。

## 同一个路口，两种选择

在多回环迷宫 `G3_loops_60_40011` 的第 22 步，机器人位于 `(27, 52)`。两种策略看到同一组 32 个候选点，[选点记录](../results/decision_40011.json)保存了每个点的坐标、预测信息增益、路径代价和网络评分。

| 策略 | 选中索引（从 0 开始） | 观测位置 | 预计能观测的未知格数 | 规划路程（格） |
|---|---:|---|---:|---:|
| BC（行为克隆） | 20 | `(36, 40)` | 306 | 21 |
| IQL（隐式 Q 学习） | 1 | `(16, 52)` | 292 | 11 |

这次 IQL 选中位置的规划路程短 10 格，预计少观察 14 个未知格。预测时还不知道墙后结构，实际新增观测和整局总路程都要通过执行验证。

**BC** 把示范轨迹中选中的候选编号作为分类标签，用交叉熵训练策略网络。**IQL** 还利用后续扫描收益与移动代价，估计这一选择的长期价值 `Q` 和当前状态的基准价值 `V`。当示范选择的优势 `Q - V` 较高时，相应样本在策略训练中的权重更大。运行时，两种网络都从有效候选中选择得分最高的位置。

## 代码入口

| 环节 | 入口 | 主要职责 |
|---|---|---|
| 接入导航 | [demo.py](../demo.py) → [highlevel_adapter.py](highlevel_adapter.py) | 加载权重，最多保留 32 个候选，编码全局信息与各点特征，用掩码排除空位 |
| 采集示范 | [highlevel_collect.py](highlevel_collect.py) | 按地图种子划分数据，用 Balanced 和 Gain 两种策略采集轨迹，记录从一次选点到下次决策的奖励和持续步数 |
| 训练 | [highlevel_train.py](highlevel_train.py) → [highlevel_model.py](highlevel_model.py) | 校验样本，依次训练 BC 和 IQL，保存模型和训练记录 |
| 评测 | [highlevel_evaluate.py](highlevel_evaluate.py) → [highlevel_report.py](highlevel_report.py) | 在保留地图上比较 BC、IQL、Balanced 和 Random，汇总到达率、覆盖率和同图路程比 |

## 复核一次真实运行

按[项目首页](../README.md)安装基础依赖和 PyTorch，在仓库根目录运行。前两条命令只需各执行一次，已解压的包可跳过。

```bash
python scripts/restore.py training
python scripts/restore.py generalization
python scripts/replay_map.py G3_loops_60_40011
```

[复算脚本](../scripts/replay_map.py)加载这张地图与两份冻结权重，在无窗口模式下各跑一局，核对任务成功标记、总路程和可达自由区覆盖率。新结果写入 `outputs/`。普通演示中的地图生成器不同，直接输入同一随机种子无法重建这张多回环地图。

- [高层选点详解](HIGHLEVEL_README.md)记录特征、损失函数、训练参数和最初 15 张测试图的结果。
- [泛化与消融结果](../results/README.md)分别比较不同策略的选点效率，以及把 IQL 样本权重固定为 1 后的变化。
- [实验复现](../docs/REPRODUCIBILITY.md)提供完整数据校验、批量评测和从头训练的命令。[项目代码结构](../CODE_MAP.md)列出导航、可视化与测试模块。
- [连续位移预实验](LEGACY_CONTINUOUS.md)保留早期直接预测位移的做法及失败记录。其模型与高层选点模型不兼容。
