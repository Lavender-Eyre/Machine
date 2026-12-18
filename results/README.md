# 实验记录

[15 张原始测试图](evaluation.json)用于检查复现。另有 90 张泛化测试图和 30 张独立验证图。复现回合单独计数。原 15 图脚本的配对统计采用 95% 可达空地覆盖率与到达终点的条件。泛化和消融采用 99% 覆盖率与到达终点的条件。

HTML 报告可下载后在浏览器中打开。GitHub 上可直接查看下方图表和 CSV 文件。

## 泛化测试

四种方法使用相同地图、起终点、步数上限和候选生成代码。按同图双方都成功的回合计算路程比。表中 `ratio_mean` 为策略路程与 Balanced 路程之比的平均值，小于 1 表示更短。

[逐图路程](generalization/paired_maps.csv) ｜ [分组统计](generalization/summary.csv) ｜ [图文报告](generalization/report.html) ｜ [多回环路口的 32 个候选](decision_40011.json)

![配对路程](generalization/paired_routes.png)

![分阶段路程差](generalization/stage_deltas.png)

## 优势加权消融

只改变 IQL 策略损失中的样本权重。每对使用相同训练种子和相同地图。缩短率按 1 减去完整模型与去加权模型的路程比计算，再对各对等权平均。汇总文件的 `delta_early` 和 `delta_late` 用完整模型减去去加权模型，负值表示这一段少走。

| 测试集 | 配对数 | 完整模型路程更短 | 平均缩短率 | 明细 |
|---|---:|---:|---:|---|
| 原 90 图 | 270 | 219 | 8.95% | [逐图](ablation/original90_pairs.csv) / [分组](ablation/original90_summary.csv) |
| 独立 30 图 | 90 | 69 | 10.22% | [逐图](ablation/holdout30_pairs.csv) / [分组](ablation/holdout30_summary.csv) |

第一个种子在原 90 图上复用了 BC 轨迹。逐参数比对显示该种子的去加权策略与 BC 策略一致，详见训练包里的 `ablation_audit.json`。独立验证使用六份冻结权重，各跑 30 张图。

[消融报告](ablation/ablation.html) ｜ [LaTeX 表格](ablation/ablation.tex) ｜ [数据与复现步骤](../docs/REPRODUCIBILITY.md)
