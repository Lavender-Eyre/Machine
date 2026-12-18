# 项目文档

[项目首页](../README.md) · [代码与函数索引](../CODE_MAP.md) · [四段演示录像](../demos/README.md)

## 系统与算法

| 文档 | 内容 |
|---|---|
| [系统架构](ARCHITECTURE.md) | 在线导航的信息流、学习模块与旧接口的依赖关系 |
| [探索与路径规划](EXPLORATION_POLICY.md) | 观测位置、巡回排序、残留区域审计和返航条件 |
| [高层选点](../offline_rl/README.md) | BC 和 IQL 的决策样本、训练与部署 |
| [三维视图](THREE_D_VIEW.md) | 车载视角、观测热力图、逐格查询、保存与回放 |
| [实验复现](REPRODUCIBILITY.md) | 恢复训练权重、核对轨迹、重跑泛化与消融实验 |
| [验证记录](VALIDATION.md) | 固定地图运行结果、测试环境和历史检查记录 |

[探索效率改进记录](EXPLORATION_QUALITY.md)和[开题方案实现记录](PROPOSAL_UPDATE.md)保留各阶段的参数与测量值。正式泛化与消融实验使用[实验记录](../results/README.md)中的配对口径。开发与测试见[维护约定](CONTRIBUTING.md)和[测试说明](../tests/README.md)。

## 课程材料

- [技术报告（Word）](technical-report.docx)和[技术路线与公式讲解（Word）](methods.docx)
- [答辩演示文稿（PowerPoint）](presentation.pptx)和[逐页讲稿（Word）](talk.docx)

Office 文件可在 GitHub 文件页下载后查看。视频的独立文件保存在 [demos/media/](../demos/media/)。
