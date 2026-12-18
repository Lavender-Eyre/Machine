# 归档、复算与消融脚本

命令均在仓库根目录执行。[实验复现](../docs/REPRODUCIBILITY.md)给出了完整运行顺序。

## 核对已有实验

| 脚本 | 输入与作用 | 输出 |
|---|---|---|
| [check_source.py](check_source.py) | 检查 Python 语法，按[原始清单](../docs/source_manifest.json)核对受保护代码及测试夹具 | 终端列出检查数量或差异 |
| [restore.py](restore.py) | 校验[归档摘要](../artifacts/SHA256SUMS)后解包。参数为 `training`、`generalization`、`ablation` 或 `all` | 训练包写入 `runs/`，另外两包写入 `records/`。已有同名目录时停止 |
| [check_results.py](check_results.py) | 从三份归档中的轨迹重新计算覆盖率分段与同图路程差，核对公开 CSV | 终端输出核对结果 |
| [verify_existing_run.py](verify_existing_run.py) | 检查训练清单、数据划分和模型记录，默认在原测试图上运行 BC 与 IQL | `runs/verification_*/verification.json` |
| [replay_map.py](replay_map.py) | 用训练包中的 BC、IQL 重跑泛化包中的指定地图，核对成功状态、覆盖率与路程 | `outputs/<地图编号>_*/` |

首次只想核对数字时，安装基础依赖后执行以下命令。若已恢复部分归档，仅解开剩余包。

```bash
python scripts/check_source.py
python scripts/restore.py all
python scripts/check_results.py
```

## 生成一批新结果

1. [G1 与 G2](../run_generalization_v1.py) 复核原 15 图，评测 60 张新图。[G3](../run_generalization_g3.py) 补充 30 张结构变化的地图。
2. [ablation_three_seeds.py](ablation_three_seeds.py) 读取上述结果和首个种子的等价性记录，再训练两个种子，比较完整 IQL 与去加权 IQL。
3. [ablation_holdout30.py](ablation_holdout30.py) 对原图轨迹作分阶段统计，用六份权重在独立 30 图上评测，保存逐图配对和汇总表。
4. [ablation_report.py](ablation_report.py) 从 `runs/ablation_holdout30/` 读取两组汇总表，在同一目录生成 HTML 与 LaTeX 报告。

批量评测脚本读取 `runs/` 中的新结果。仅复核历史数据时，使用上方的归档检查命令即可，无需重新训练。
