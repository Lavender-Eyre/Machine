# 实验归档

归档用于复核既有结果，包含运行配置、模型和逐回合数据。直接查看统计结论可打开[实验记录](../results/README.md)。

| 文件 | 恢复位置 | 用途 |
|---|---|---|
| [training.zip](training.zip) | `runs/hierarchical_20261017/`、`runs/ablation_unit_weight_20261018/` | 180 局示范、训练清单、原始评测、首个种子的模型与去加权等价性记录 |
| [generalization.zip](generalization.zip) | `records/generalization_v1/`、`records/generalization_g3/` | 15 张复现图、90 张泛化图和四种方法的运行轨迹 |
| [ablation.zip](ablation.zip) | `records/ablation_three_seeds/`、`records/ablation_holdout30/` | 补充训练种子、原图配对和独立验证的逐回合记录 |

在仓库根目录运行 `python scripts/restore.py all` 可恢复全部归档。脚本先按 [SHA256SUMS](SHA256SUMS) 校验压缩包，遇到同名目录会停止。已恢复部分数据时，将 `all` 换成尚未恢复的包名，不含 `.zip` 后缀。

[按地图复算与结果检查](../scripts/README.md) · [完整实验流程](../docs/REPRODUCIBILITY.md)
