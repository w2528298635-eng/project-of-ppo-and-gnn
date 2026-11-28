# Vehicle–Task Relational GNN-PPO

## V2 全数据训练说明

本隔离实验把 35 个保留日期、4,489 条订单统一放入训练池。数据目录中原有的
`train`、`validation`、`test` 仅作为历史存储标签，训练器不再按它们划分数据。

订单边的语义仍是 `O_i -> O_j`，表示 `O_j` 可以成为 `O_i` 的潜在后继；但 GNN
消息从 `O_j` 回传给 `O_i`，使当前订单在被打分时能够考虑后续连接质量，而不额外
增加反向边。

`training_total_tardiness` 和 `best_training.pt` 都是训练集内指标，只能用于判断
优化是否稳定、训练是否收敛，不能作为验证/测试性能或泛化能力的证据。

本项目使用真实造船厂历史工单和无向厂区路网，研究“不拼单、无司机维度、车辆任务序列只允许末尾追加”的静态车辆—订单调度。它是独立新项目；旧调度算法、Excel 与地图文件均只读。

## 问题与方法

- 每笔订单是一个原子任务：`空驶 → 装货 → 载货运输 → 卸货`，由同一车辆连续完成。
- 硬约束：车辆类型匹配且吨位不低于订单最低规格。
- 空驶与载货运输时间来自无向路网 Dijkstra；装卸时间由固定种子独立生成 5–10 分钟整数。
- 主目标是最小化总延迟，次目标是车辆工时不均衡：`J = -总延迟/(任务数 × H_ref) - 0.05 × 最终工时不均衡`。
- 状态图包含车辆节点、未分配订单节点、动态车辆—订单候选边，以及订单间 top-k 空驶后继边。
- Actor-Critic 使用原生 PyTorch 关系消息传递网络，PPO 负责训练；已分配订单从下一状态图中删除。

## 数据结果

- 原始历史工单 5,535 条；坐标与路网投影后保留 4,489 条。
- 35 个日期实例全部进入训练池，不设置验证集和测试集。
- 58 辆车；真实数据包含叉车、牵引车、货车、汽车吊四类。
- 路网为 39 个节点、45 条无向边、单连通分量。

## V2 训练结果

运行 `all_data_v2_seed20260920` 完整完成 100 次 10 单更新和 300 次 50 单更新。固定训练监测总延迟从 9,607.04 降至最佳 1,644.24，下降 82.89%；第 400 次为 1,674.77。模型明显学习并进入较优区域，但中途仍会反弹到 2,300–2,600，因此尚未严格稳定收敛。

最佳检查点在全 4,489 单训练数据上的结果：

| 策略 | 日均总延迟/分钟 | 单均延迟/分钟 | 准时率 | 日均 Makespan/分钟 |
|---|---:|---:|---:|---:|
| PPO | 508.96 | 2.88 | 92.45% | 198.84 |
| ECT | 382.83 | 2.13 | 92.84% | 194.26 |
| Random（1轮） | 2,591.43 | 15.01 | 75.35% | 343.50 |

PPO 相比 Random 降低约 80.36% 的日均总延迟，但仍比 ECT 高约 32.94%。这些都是训练集内结果，只能衡量拟合与优化状态，不能说明对新日期的泛化能力。

## 环境与复现

环境为 Python 3.12.3、PyTorch 2.5.1+cu121 和 NVIDIA RTX 3050 Ti Laptop GPU。核心命令：

```powershell
.venv\Scripts\python.exe -m pytest --basetemp .pytest_tmp -p no:cacheprovider -q
.venv\Scripts\python.exe scripts\prepare_data.py --config configs\base.yaml
.venv\Scripts\python.exe scripts\rebuild_all_normalization.py --processed-dir data\processed
.venv\Scripts\python.exe scripts\benchmark_pipeline.py --config configs\train_all.yaml --device cuda --sizes 10 50 100 200
.venv\Scripts\python.exe scripts\train.py --config configs\train_all.yaml --device cuda --seed 20260920 --run-name all_data_v2_seed20260920
.venv\Scripts\python.exe scripts\evaluate.py --config configs\train_all.yaml --checkpoint checkpoints\all_data_v2_seed20260920\best_training.pt --split all --device cuda --seed 20260920 --random-rollouts 1 --output-dir results\all_data_v2_seed20260920\full_all_data_evaluation
.venv\Scripts\python.exe scripts\plot_training.py --results-dir results\all_data_v2_seed20260920
.venv\Scripts\python.exe scripts\verify_deterministic_evaluation.py --config configs\train_all.yaml --checkpoint checkpoints\all_data_v2_seed20260920\best_training.pt
.venv\Scripts\python.exe scripts\verify_read_only_sources.py --config configs\base.yaml --verify data\audit\source_manifest.preparation.json
```

中断后使用同一 run name 和 `--resume checkpoints\all_data_v2_seed20260920\latest.pt` 恢复。

## 主要产物

- 最佳/最新断点：`checkpoints/all_data_v2_seed20260920/{best_training,latest}.pt`
- 日志：`results/all_data_v2_seed20260920/training_metrics.jsonl`
- 评估：`results/all_data_v2_seed20260920/full_all_data_evaluation/`
- 曲线：`reward_curve.png`、`training_tardiness.png`、`loss_curves.png`
- 结论：`results/all_data_v2_seed20260920/convergence_report.md`
- 数据审计：`data/audit/`；处理后实例与路由缓存：`data/processed/`

## 当前局限

- 静态全信息场景，不含动态到单、司机、拼单、单行/禁行/车型限行和实时交通。
- 截止时间为可复现软交期，装卸时间为 5–10 分钟模拟值，而非实测。
- 所有数据用于训练，因此本轮没有独立泛化证据；仍需多种子和未来新增日期评估。
- 第一阶段未做语义识别、消融实验和更丰富的运筹学基线。
