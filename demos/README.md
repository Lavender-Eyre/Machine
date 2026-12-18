# 演示录像与交互回放

四段 MP4 共 1 分 21 秒。点击标题进入 GitHub 文件页，或使用「原视频」将文件保存到本地。播放录像无需安装 Python、MuJoCo 或加载模型。

| 录像 | 重点画面 | 对应实现 | 下载 |
|---|---|---|---|
| [01　三维建图 · 18 秒](media/01_mujoco_exploration.mp4) | 转过墙角，侧向通道才出现在场景和小地图中。车载小窗同步更新。 | [射线](../sensor.py) · [栅格](../mapping.py) · [三维视图](../viewer_3d.py) | [原视频](https://raw.githubusercontent.com/Lavender-Eyre/Machine/main/demos/media/01_mujoco_exploration.mp4) |
| [02　探索到终点 · 22 秒](media/02_tour_to_goal.mp4) | 第 188 步切换到终点导航，第 195 步到达。 | [巡回选点](../exploration_tour.py) · [模式切换](../demo.py#L500) · [路径搜索](../astar.py) | [原视频](https://raw.githubusercontent.com/Lavender-Eyre/Machine/main/demos/media/02_tour_to_goal.mp4) |
| [03　IQL 与 BC · 25 秒](media/03_iql_bc.mp4) | 左侧 IQL，右侧 BC。观察第 22 步的首次选点分歧如何影响后续探索。 | [选点接口](../offline_rl/highlevel_adapter.py) · [策略网络](../offline_rl/highlevel_model.py) | [原视频](https://raw.githubusercontent.com/Lavender-Eyre/Machine/main/demos/media/03_iql_bc.mp4) |
| [04　地图查询 · 16 秒](media/04_map_inspector.mp4) | 查看单格观测次数，框选时间区间，比较新增已知格数和实走距离。 | [交互面板](../visual_dashboard.py) · [历史记录](../visual_history.py) · [区间统计](../visual_metrics.py) | [原视频](https://raw.githubusercontent.com/Lavender-Eyre/Machine/main/demos/media/04_map_inspector.mp4) |

## 如何看懂运行画面

![MuJoCo 视图与同一时刻的观测栅格](overview.png)

左侧的墙体来自已观测栅格。右侧青色曲线是实际轨迹，绿色点是探索前沿，金色标记指向当前观测目标。热力图表示每格被看到的次数。界面中的已知比例包含墙体，实验成功判据使用可达空地覆盖率。

## 录像 03 中的同图对照

![多回环地图第 22 步的选点差异](decision.png)

两种策略从同一位置出发。IQL 选了左侧的 `(16, 52)`，BC 选了右下方的 `(36, 40)`。这一步预测路径代价相差 10 格。整局路线相差 344 格，其中还包括后续观测与决策造成的差别。[32 个候选的原始记录](../results/decision_40011.json) · [训练与推理](../offline_rl/README.md)

要核对这两条路线，请按[首页](../README.md)安装学习依赖并恢复 `training`、`generalization`，然后运行下面的命令。它会读取保存的多回环地图并重新执行两份模型，将结果写到 `outputs/`。普通迷宫生成器即使用相同种子也不会生成这张 G3 地图。

```bash
python scripts/replay_map.py G3_loops_60_40011
```

## 生成可交互的历史回放

在仓库根目录运行。第一条仿真命令可在无窗口环境采集轨迹，最后一条需要安装显示依赖并具备图形界面。打开历史回放后可暂停、拖动时间轴或逐格查询。

```bash
mkdir -p outputs
python -m pip install -r requirements-viewer.txt
python demo.py --headless --auto-goal --size 40 --seed 7 --no-coverage-benchmark \
  --replay-output outputs/tour.replay.npz --output outputs/replay-example.pkl
python demo.py --replay outputs/tour.replay.npz --speed 16
```

## 在三维窗口中运行学习策略

需要显示和学习依赖，且已恢复训练包。下面在普通 40 × 40 迷宫上运行 IQL。比较 BC 时将 `iql_final.pt` 换为 `bc_final.pt`，同时将输出文件名换为 `outputs/bc.pkl`。

```bash
mkdir -p outputs
python demo.py --view 3d --auto-goal --size 40 --seed 20003 \
  --highlevel-checkpoint runs/hierarchical_20261017/models/iql_final.pt \
  --complete-coverage --residual-cell-limit 0 --no-detail-scan \
  --max-steps 5000 --no-coverage-benchmark --output outputs/iql.pkl
```

[视角控制与回放操作](../docs/THREE_D_VIEW.md) · [实验记录](../results/README.md) · [返回项目首页](../README.md)
