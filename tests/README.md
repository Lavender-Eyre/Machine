# 测试与回归

在仓库根目录执行。源码检查仅依赖 Python 标准库。完整测试需要[项目首页](../README.md)所列的基础、可视化和学习依赖。

```bash
python scripts/check_source.py
MUJOCO_GL=egl MPLBACKEND=Agg python -m unittest discover -s tests -t . -v
```

## 按功能定位测试

| 模块 | 重点检查 | 代表用例 |
|---|---|---|
| 扫描与地图 | 补扫覆盖、拓扑增量更新与历史实现的一致性 | [补扫](test_detail_scan.py) · [拓扑](test_topology_incremental.py) |
| 探索决策 | 巡回选点、比较策略、低收益残留处理 | [Tour](test_exploration_tour.py) · [比较策略](test_comparison_policy.py) · [残留](test_skip_residuals.py) |
| 安全与任务结束 | 圆形足迹、完成条件、不可达终点 | [机器人足迹](test_robot_footprint.py) · [完成审计](test_completion_certificate.py) · [无效终点](test_invalid_goal_exploration.py) |
| 高层学习 | 候选编码、转移数据、模型更新、策略接入 | [接口](test_highlevel_adapter.py) · [数据](test_highlevel_data.py) · [模型](test_highlevel_model.py) · [接入](test_highlevel_hooks.py) |
| 仿真与回放 | 二维与三维导航一致性、信息面板、历史读取 | [三维](test_3d_demo.py) · [面板](test_visual_dashboard.py) · [回放](test_visual_replay.py) |
| 评测与源码校验 | 固定地图评测、文件缺失与变化、脚本语法 | [泛化评测](test_generalization_v1.py) · [源码检查](test_check_source.py) |

下面的命令单独复查安全与任务结束条件。

```bash
python -m unittest tests.test_robot_footprint tests.test_completion_certificate \
  tests.test_invalid_goal_exploration -v
```

[历史拓扑夹具](fixtures/README.md)仅供回归测试。测试记录见[验证说明](../docs/VALIDATION.md)。核对模型在实际迷宫中的表现，请使用[固定地图复算](../scripts/README.md)。
