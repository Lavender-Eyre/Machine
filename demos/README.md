# 仿真和回放

| 录像 | 观察重点 |
|---|---|
| [三维探索，18 秒](media/01_mujoco_exploration.mp4) | 机器人转过墙角后，侧面通道才出现在地图上。|
| [探索到终点，22 秒](media/02_tour_to_goal.mp4) | 第 188 步切换到终点导航，第 195 步到达。|
| [逐格查询，16 秒](media/04_map_inspector.mp4) | 查看观测次数，框选时间区间，比较新增已知格与实走距离。|
| [IQL 与 BC，25 秒](media/03_iql_bc.mp4) | 第 22 步首次选点分歧。左侧 IQL，右侧 BC。|

## 保存自己的回放

在项目根目录下安装显示依赖，确保系统支持 OpenGL 和窗口显示。

```bash
mkdir -p outputs
python demo.py --auto-goal --view 3d --size 40 --seed 7 --speed 16 \
  --replay-output outputs/tour.replay.npz --output outputs/tour.pkl
python demo.py --replay outputs/tour.replay.npz --speed 16
```

## 切换到 IQL

先按[安装说明](../README.md)解包训练权重。需要比较 BC 时，将文件名换成 `bc_final.pt`，同时更换输出文件名。

```bash
python demo.py --view 3d --auto-goal --size 40 --seed 20003 \
  --highlevel-checkpoint runs/hierarchical_20261017/models/iql_final.pt \
  --complete-coverage --residual-cell-limit 0 --no-detail-scan \
  --max-steps 5000 --no-coverage-benchmark --output outputs/iql.pkl
```

[视角控制](../THREE_D_VIEW.md) ｜ [实验记录](../results/README.md)
