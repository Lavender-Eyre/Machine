# 实验复现

所有命令在仓库根目录执行。先按[项目首页](../README.md)安装依赖。模型使用 CPU 训练和评测，完整回归另需可视化依赖。源码校验基于文件字节，请保留 [.gitattributes](../.gitattributes) 的换行设置。G3 生成器保留原始字节。

## 核对已有结果

首次使用可一次解开三个包。如果已按首页复算视频 03，只需将下面第一条命令换为 `python scripts/restore.py ablation`。若只解开过训练包，则分别恢复 `generalization` 与 `ablation`。已恢复所有包时跳过第一条。

```bash
python scripts/restore.py all
python scripts/check_results.py
python scripts/verify_existing_run.py --source . --run runs/hierarchical_20261017
python scripts/replay_map.py G3_loops_60_40011
```

| 归档 | 解包位置 | 内容 |
|---|---|---|
| [training.zip](../artifacts/training.zip) | `runs/` | 180 局示范采集记录、原始 60 回合评测、首个训练种子的 BC、完整 IQL、去加权 IQL 及训练配置 |
| [generalization.zip](../artifacts/generalization.zip) | `records/` | 15 张复现图和 90 张泛化图，四种方法的 420 份轨迹与日志 |
| [ablation.zip](../artifacts/ablation.zip) | `records/` | 另两个种子的模型和原图评测，独立 30 图、180 回合验证与分阶段统计 |

解包时校验 [SHA256SUMS](../artifacts/SHA256SUMS)。各子目录对应关系见[归档清单](../artifacts/README.md)。归档保留原实验的配置和校验记录，运行入口按当前仓库查找文件。仅加载可信来源的模型。

`check_results.py` 从轨迹中找出首次达到 90% 可达空地覆盖的位置，核对逐图 CSV、模型和地图摘要，复算 270 对与 90 对结果。运行这一项只需要 NumPy 和 Python 标准库。后两条命令会用 PyTorch 执行导航。指定地图重跑的输出分开保存在 `outputs/`，不改动归档。

## 从冻结权重开始跑批量评测

只需要解开训练包。新结果保存在 `runs/`，历史对照文件保存在 `records/`。下列命令按顺序执行，默认使用训练种子 20261018 的权重。

```bash
python run_generalization_v1.py --workers 1
python run_generalization_g3.py
python scripts/ablation_three_seeds.py
python scripts/ablation_holdout30.py
python scripts/ablation_report.py
```

1. 先复测 15 张旧图，再运行 G1 和 G2，共 300 回合。只生成地图可加 `--build-only`，继续时使用 `--resume`。
2. G3 由树状、多回环和窄门房间各 10 张组成。先验收 3 张图的 12 个回合，随后完成余下 108 个。
3. 三种子脚本读取首个种子的权重等价检查，再训练 20261019 和 20261020 的完整与去加权模型。每个组合更新 4,000 次，分别跑 90 张图。训练和评测有并行任务，不用耗时比较算法优劣。
4. 独立验证重新固定 30 张图，包括边长 50、100 和多回环 60。每张图使用六份权重，最后按同图、同种子配对。输出在 `runs/ablation_holdout30/`。分阶段阈值为 90%，任务成功仍要求覆盖至少 99% 并到达终点。

## 重新采集与训练

以下流程独立保存到 `runs/reproduction/`。可用来检查训练实现。重新训练产生的模型应连同新清单、数据和评测记录一起保存。

```bash
python -m offline_rl.highlevel_collect --out runs/reproduction/data \
  --train-maps 80 --validation-maps 10 --test-maps 15 \
  --sizes 40 60 80 --seed-start 20000 --max-steps 5000 --workers 3
python -m offline_rl.highlevel_train --manifest runs/reproduction/data/manifest.json \
  --out runs/reproduction/models --updates 4000 --batch-size 64 \
  --hidden-dim 64 --seed 20261018 --threads 2
python -m offline_rl.highlevel_evaluate --manifest runs/reproduction/data/manifest.json \
  --models runs/reproduction/models --out runs/reproduction/evaluation \
  --split test --methods iql bc balanced random --workers 3
python -m offline_rl.highlevel_report --run-dir runs/reproduction
```

80 张训练图提供 8,888 条高层决策样本。训练、验证、测试按地图种子隔离。每次选点可能持续多个控制步，高层动作只指定候选编号。详见[训练说明](../offline_rl/HIGHLEVEL_README.md)。
