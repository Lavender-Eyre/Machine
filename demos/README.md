# 答辩关键 Demo

本次仅整理代码。`media/` 尚无视频，不表示已完成录屏。建议后续录制以下三段，每段 30–60 秒，画面和终端指标对应同一回合。

| Demo | 展示重点 | 运行方式 |
|---|---|---|
| 未知环境探索 | 空白选点、局部地图出现、安全探索、最终到终点 | 根目录 `python demo.py --view 3d --size 40 --seed 20003 --output outputs/manual.pkl` |
| 回放与机器人视角 | 时间轴、逐帧/倍速、机器人相机与历史帧联动 | `python demo.py --replay outputs/exploration.replay.npz --speed 16` |
| 学习观测位置 | BC/IQL 选择观测位置、A* 执行、覆盖及路径结果 | 使用 docs/REPRODUCIBILITY.md 最后一条命令，需先训练或取得可信 checkpoint |

先 `mkdir -p outputs`。录制固定任务可加 `--auto-goal`；交互选点时地图不展示真值。
无显示服务器用 `--headless --replay-output outputs/exploration.replay.npz` 生成回放，之后在有显示的环境播放。

图片/短视频放 `demos/media/`，附上种子、命令、策略、最终状态和是否加速。录屏不能用成功画面替代完整失败统计。
后续上传前核对文件大小；较大的完整视频或模型使用仓库 Release 或外部归档，不混入源码历史。
