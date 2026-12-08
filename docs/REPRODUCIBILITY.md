# 复现流程

以下命令从项目根目录执行，产物写入新的 `runs/reproduction`。训练/评测目录应不存在，防止覆盖；采集续跑须显式 `--resume` 且源码、协议一致。

```bash
python -m offline_rl.highlevel_collect --out runs/reproduction/data   --train-maps 80 --validation-maps 10 --test-maps 15   --sizes 40 60 80 --seed-start 20000 --max-steps 5000 --workers 3

python -m offline_rl.highlevel_train --manifest runs/reproduction/data/manifest.json   --out runs/reproduction/models --updates 4000 --batch-size 64   --hidden-dim 64 --seed 20261018 --threads 2

python -m offline_rl.highlevel_evaluate --manifest runs/reproduction/data/manifest.json   --models runs/reproduction/models --out runs/reproduction/evaluation   --split test --methods iql bc balanced random --workers 3

python -m offline_rl.highlevel_report --run-dir runs/reproduction

python demo.py --auto-goal --size 40 --seed 20003 --max-steps 5000   --highlevel-checkpoint runs/reproduction/models/iql_final.pt   --complete-coverage --residual-cell-limit 0 --no-detail-scan   --no-coverage-benchmark --output outputs/learned.pkl
```

最后一条前先 `mkdir -p outputs`。训练需要完成的采集 manifest；不会自动跳过采集失败。
训练与验证按地图种子隔离，测试地图不用于训练。源码 hash、特征维度、持续时间和终止语义均有合同校验。
整理版保持生产源码字节不变，但复现实验仍应重新生成并保存自身的 manifest。

上述 80/10/15 地图与固定参数来自现有实验方案，不是文献保证的最优设置。新算法应另设保留测试集，并补充训练随机种子、噪声及跨生成器验证。

## 随结果保存

- 精确命令、Python/依赖版本、源码 hash、地图种子划分。
- `manifest.json`、训练配置、训练日志、完整评测记录，包括失败和超时。
- 到达率、可达自由覆盖率、路径长度、控制步数、运动拒绝和计算耗时。
- 路径比较使用相同成功条件和配对地图；不同覆盖协议不能混合平均。

当前 `results/evaluation.json` 是之前实验的归档证据；本整理没有重新训练，也没有替换该历史结果。
