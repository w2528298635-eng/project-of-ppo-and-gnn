# Scarcity-Gated Counterfactual Critic Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现并严谨检验“训练期稀缺资源成对续排监督动作级 Critic，推理期纯 Actor”的 PPO 方法候选，而不是预设它能获胜。

**Architecture:** 保持 V3.2 生成器、图、环境、奖励和旧训练入口不变；新增独立 V3.2 分支采集器、动作 Q 头、PPO 更新器和版本化实验入口。先 TRAIN-only 筛查，再冻结协议做四臂成对训练，最后按数据封存边界评价。

**Tech Stack:** Python 3.12、PyTorch、NumPy、pytest；复用项目现有 V3.2 图和 `VehicleTaskEnv`，不安装新依赖。

**Spec:** `docs/superpowers/specs/2026-11-22-scarcity-counterfactual-critic-design.md`；数据/论文边界另见 `docs/superpowers/specs/2026-11-12-heterogeneous-resource-route-benchmark-design.md`。

## Global Constraints

- 只修改本方案列明的新版本源码、测试、文档和新输出；唯一可改的旧源码是经逐元素回归测试保护的 `v3_model.py` 内部接口提取。旧 `data/`、`results/`、`checkpoints/`、`diagnostics/` 封存产物只读。现仓库大量文件未跟踪，不得清理或覆盖。
- 使用 V3.2 manifest SHA-256 `2ade5980527aa068f0d8ff437dbe26ee6666939c8dcc3f612539ca0a32316e0d`；正式运行前复核身份。TEST 不读取，confirmation 在方法冻结前不读取。
- 保持原图、合法动作、奖励 `-step_tardiness/720`、四完整日/更新、原 PPO clip `.2`、LR `3e-5`、entropy `.01`、KL `.02`、epochs `4`、有效批 `32`、微批 `2`、gamma `1`。任何变更单独列为新实验，不混入方法对照。
- A/B/C/D 从相同随机 Actor 初值和成对 TRAIN 日顺序启动；独立 RNG 流分别负责日抽样、Actor 采样、分支采样、优化打乱，避免加分支改变原始日抽样序列。
- 不以旧 V3.2 单种子、按 18 天 DEVELOPMENT 选出的 update120 当作新四臂的匹配对照；需重新训练 A。不能把 150 天 DEVELOPMENT 当独立 TEST。
- 同更新数四臂是方法比较，不是同计算成本比较；如要主张同预算优势，须另行预登记等墙钟基线，不得从现有四臂结果推断。
- 训练期分支不进入推理路径；推理只调用 Actor 的合法动作 logits 并取 argmax。记录完整日/720 证书和失败，不筛除失败日。
- 每一阶段失败或资源不足即保留证据并停下，不更改门槛、补日、补种子、重命名重跑；任何扩大计算先给出实测时间/显存/磁盘估算与停机界限。

## Review Focus

1. 同状态两分支若动作相同或前缀不同：必须由 Task 2 的重放/随机流测试发现，不能伪造差异。
2. 行动集合排序或掩码改变：Task 2/3 的测试必须证明 Q、logits、环境动作索引逐项一致。
3. Q 的未来信息泄漏或梯度串入 Actor 编码器：Task 3 测试必须检查只用当前可见字段、Q loss 对共享参数零梯度。
4. 续排超过 720：Task 2/4 测试必须保留完整路径并标记不达标；不完整或 reward/拖期不符才失败关闭，不能删行后继续。
5. DEV 选择污染 confirmation/TEST 或把额外分支算成免费：Task 4/5 的封存、固定终点、成本口径测试和报告必须揭示。

---

### Task 1: 冻结旧证据、接口和实验协议

**Files:**
- Read only: `src/vehicle_task_rl/rebuild/{v3_model,v3_graph,v3_micro_ppo,v32_ppo,v32_reader}.py`、`experiments/ppo_v32_train_20261113.py`、十月 `first4/spread4` 结论。
- Create: `diagnostics/ppo_v32_counterfactual_20261122/protocol.json`（首次实施时版本化输出，不由本计划提前生成）。
- Test: `tests/rebuild/test_v32_counterfactual_protocol.py`。

**Interfaces:** `freeze_protocol(root: Path, config: dict) -> dict` 输出源 SHA、数据身份、四臂、种子、更新数、分支额度、划分读取许可与预算；正式训练必须验证它不可被结果后修改。

- [ ] 写 RED 测试：旧 manifest/权重被改、TEST/confirmation 提前读取、四臂随机日顺序不相同、缺固定最终更新数时拒绝启动。
- [ ] 运行本文件的 pytest，确认上述测试先失败。
- [ ] 最小实现协议冻结；读十月负结果并写一段“本次与旧实验不同处”，不得重用 BC4 或其旧批次。
- [ ] 跑本文件测试与现有 `tests/rebuild/test_v32_ppo.py`，确认通过；提交只涉及本任务的新文件。

### Task 2: 稀缺状态检测与成对续排

**Files:**
- Create: `src/vehicle_task_rl/rebuild/v32_counterfactual_branch.py`。
- Test: `tests/rebuild/test_v32_counterfactual_branch.py`。

**Interfaces:** `select_branch_state(day, original_path) -> BranchSpec | None` 按 spec 只从原路径当前可见状态选每日最多一处；`rollout_pair(model, day, prefix, spec, rng_state, *, repeats=2) -> PairReceipt` 返回两动作各两条完整后缀与均值；`PairReceipt` 包含原路径/动作索引、行动对、每次 reward/拖期/完工/720/随机流及 source identity。

- [ ] 写 RED 测试：两车三单人工日命中 H/L；非稀缺日不命中；同类别/吨位/交期窗/tie-break；不得用最终拖期挑状态。
- [ ] 跑测试确认失败，再实现确定性门控与前缀重放；每个分支从同一冻结旧策略续排，独立且配对的随机流，不写原环境/RNG。
- [ ] 补 RED 测试并实现：相同强制动作+相同随机流产生相同后缀；行动顺序/掩码恒等；两分支合法且完整；`sum(reward)*-720` 与拖期一致；超过 720 保留并标记，不完整/非有限/缺单/索引越界才失败关闭。
- [ ] 跑本文件测试和原 `test_v32_ppo.py`，确认通过；提交。

### Task 3: 动作级 Q-Critic 与受控 PPO 优势

**Files:**
- Create: `src/vehicle_task_rl/rebuild/v32_action_critic.py`、`src/vehicle_task_rl/rebuild/v32_counterfactual_ppo.py`。
- Test: `tests/rebuild/test_v32_action_critic.py`、`tests/rebuild/test_v32_counterfactual_ppo.py`。

**Interfaces:** `V32ActionValueActorCritic.forward(graph) -> (logits, state_value, action_values)`，动作 Q 与合法 action_pairs 严格同序；`counterfactual_ppo_update(model, optimizer, original_entries, pair_receipts, *, arm, update_index, config, rng) -> dict` 返回实际优化覆盖、Q loss、分支数、KL、梯度步和 finite 状态。

- [ ] 写 RED 测试：Q 输出每个合法动作一值、mask/批处理顺序正确；原 Actor/state-value 在加载同权重后输出未变；Q 监督目标含即时步奖励与后缀且尺度仍为 `/720`。
- [ ] 实现独立 Q 头；Q loss 的候选嵌入必须 `detach`，测试其不改变共享编码器/Actor 梯度。若需改 `v3_model.py` 以复用动作嵌入，先做原模型逐元素回归测试，再仅提取无语义改变的内部方法。
- [ ] 写 RED 测试：前 10 更新 Actor 与原 PPO 优势一致；第 11 起 B/C 使用同一稀缺预选状态、D 使用随机灵活预选状态的 detached `Q_old(s,a)-Σπ_old Q_old(s,b)`；非预选状态仍用原 MC-old-V；全批一次标准化；零优势、单合法动作和错误 Q 顺序均安全处理。
- [ ] 最小实现原 PPO clip/value/entropy/KL 语义的复用或等价封装；不直接用“分支样本均值差”替换 Actor 优势，不让新 Q 更新后的值反向重标同一旧 rollout。
- [ ] 跑新测试与原 `test_v3_micro_ppo.py`、`test_v32_ppo.py`；确认 A 臂与原 PPO 同种子短轨迹数值一致；提交。

### Task 4: 四臂运行、封存和推理隔离

**Files:**
- Create: `experiments/ppo_v32_counterfactual_20261122.py`。
- Test: `tests/rebuild/test_v32_counterfactual_run.py`。

**Interfaces:** `run_arm(config, arm, seed) -> RunReceipt`，只写版本化新目录；`evaluate_actor_only(checkpoint, days) -> list[dict]` 不读 Q、不做分支；`RunReceipt` 含完整 day IDs、原始/分支轨迹、checkpoint SHA、有限张量、更新/墙钟/环境步数、720 和安全状态。

- [ ] 写 RED 测试：A/B/C/D 共用预生成日索引；C/D 每日分支数相同、C 无状态时 D 也为零、D 的同任务车辆选择与冻结规则一致；B 不跑替代分支；Actor-only 推理中调用分支器即失败；损坏数据 SHA、重复 run claim、半写 checkpoint 均拒绝发布。
- [ ] 实现独立四臂 runner 与原子 checkpoint/日志；冻结 old policy 后再收集原路径和分支，分支不进入原 PPO buffer；运行异常保留完整路径与失败标志，不发布比较。
- [ ] 在小型 TRAIN 日做 CPU smoke：四臂各完成一轮更新，所有权重 finite、更新确有发生、四臂配置无意外差异；运行针对性与相关回归测试，记录完整命令和退出码；提交。

### Task 5: 先验门槛、正式比较与论文边界

**Files:**
- Create: `diagnostics/ppo_v32_counterfactual_20261122/实施记录.md`、新版本 results/receipt（运行时生成）。
- Test: `tests/rebuild/test_v32_counterfactual_report.py`。

**Interfaces:** `screen_gate(train_probe_receipts) -> dict` 与 `summarize_paired_runs(receipts) -> dict`；输出全日配对拖期、720、稀缺/非稀缺分层、Q 排序、时间/环境步成本与种子区间，不可筛选有利日。

- [ ] 在任何正式结果前预登记 3 个新种子、固定更新终点、20-update TRAIN-only screen、该 screen 不用于拟合的 TRAIN 诊断日 ID、最多每日 1 关键状态/2 次配对续排、主指标/停机条件，并对一轮实测耗时/显存/磁盘外推。资源不够就暂停申请新预算，不暗减分支数或更新数。
- [ ] 运行 TRAIN-only screen；若关键状态覆盖低于 5% 的训练日，或在未用于 Q 拟合的 TRAIN 分支对上排序准确率不高于 50%，或无法完成全路径/720 状态核验，则记录负结果并停止，不移动阈值重试。排序相同记 0.5，样本数不足则记“无结论”并停止，不冒称超过随机。
- [ ] 通过后以 3 个冻结种子、固定 190 更新/种子训练 A/B/C/D；若资源不足，先呈报实际估算，不能用旧 120-update 挑选成绩替代。主比较为同更新数和同原始日数；另报告实际墙钟、环境步数与额外分支成本，不把它们冒充等预算对照。若需等墙钟比较，先单独预登记新增基线和预算。
- [ ] 四臂固定最终 checkpoint 在 DEVELOPMENT 150 日全部完整评测，报告 paired 日级分布、各规模/场景和稀缺层，不用最优 DEVELOPMENT checkpoint。预设推进门槛：C 比 A、B、D 的跨种子平均拖期都更低，至少 2/3 种子各自优于 A，C 在任何日无新增 720 失败，且不依赖单个异常日；否则停止肯定主张。
- [ ] 方法/模型/门槛冻结后仅一次读取 confirmation；只在同样方向且 720 无失守时准备论文阶段。TEST 仍不触碰，直到强规划基线、非图/图边消融和论文全部评价方案冻结。最终报告区分“方法筛查通过”“独立确认通过”“论文结论”；任一缺失都不声称已证实创新。

## Self-review and handoff

- [ ] 逐项核对 spec 与 Task 1–5：每项约束都有测试或运行收据；五个 Review Focus 都有对应测试。
- [ ] 对照十月旧实验确认新方法并非“直接分支差替换优势”的重复，审查 Q 损失 detach、旧策略冻结和纯 Actor 推理三处核心差异。
- [ ] 开始实施前由执行模型复核本计划的计算可行性、伦理/论文表述和任何与现场状态不符处；若要改变冻结科学设计，先向用户提出修订，不在看结果后悄悄修改。
