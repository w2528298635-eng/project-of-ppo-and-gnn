# PPO 与 GNN 项目：复现材料与智能体交接

交接日期：2026-11-28（Asia/Shanghai）。本包对应已完成的 V3.2 四臂反事实 Critic 实验。请先阅读本文，再阅读源代码和封存协议。

## 1. 当前状态和最先需要知道的事

- 正式实验 `ppo_v32_counterfactual_durable_20261123_001` 已完成：3 个种子 × 4 臂 × 190 次更新；正式日志共 2280 行。
- 12 份 DEVELOPMENT 结果，每份覆盖同一组 150 个日实例；所有评估日均完整完成且在 720 分钟内完成。
- 主候选 C 没有显示预期收益。D 均值最低，但只有 3 个种子，不能宣称稳定优越性或已经证明该机制有效。
- 训练器和 watchdog 已正常退出；监督自动化已删除。历史 `campaign.lock` 文件仍保留，它的存在不等于 OS 锁仍被占用；`campaign_state.json` 的历史 PID 也不表示进程仍运行。
- TEST / confirmation 没有被本轮训练或模型评价读取。打包与校验仅将这些封存文件作为不透明字节复制和计算哈希，不对其进行反序列化、模型推理或结果分析。
- 用户明确要求：未来启动任何新训练前，先评估实验规模、现有算力、预计耗时及资源需求，并向用户说明是否应换更强设备。打包材料不构成启动新训练、重跑旧实验或打开保留集的授权。

## 2. 本项目研究什么

研究静态已知全天订单的车辆—订单调度。每步同时选择“下一张订单”和“负责车辆”，任务追加到车辆路线末尾。车辆类别和吨位必须满足订单需求，车辆位置影响空驶时间。

每个订单包含空驶、装货、载货运输、卸货；车辆完成当前工作后才能接续工作。主要目标是减少完整日总拖期，同时报告是否所有工作都在 720 分钟内完成。

这是基于历史订单模板和路线证据构造的可复现合成基准，不应被描述为原封不动的真实生产日。吨位需求包含历史派车规格代理，装卸时长和交期含合成设定；论文或报告应披露。

## 3. 整体方法，用容易理解的话说明

```text
封存的日实例（车辆、订单、路程）
  → 调度环境给出当前状态和合法动作
  → 把车辆和订单构建为图
  → GNN 汇总车辆能力、订单关系、时间压力和资源竞争
  → Actor 对合法“车辆—订单”选择打分并选择动作
  → 环境执行动作，产生延误和奖励
  → 完整日结束后，用 PPO 更新 Actor / Critic
```

Actor 是“调度员”；Critic 是预测后续成绩的“教练”。普通 V-Critic 预测整个局面的成绩，动作 Q-Critic 对每个合法选择预测成绩。

稀缺资源例子：高吨位车辆 H 可做普通单和重载单，低吨位车辆 L 只能做普通单。如果现在把普通单交给 H，可能影响之后只有 H 能做的订单。C 组在这种关键状态从同一前缀出发，分别强制 H / L 接同一订单，再由冻结的旧 Actor 随机安排完当天。每个动作续排两次，用配对私有随机流，生成动作价值的训练标签。它们是有随机误差的样本估计，不是精确 Q 或已证明的因果效应。

D 组用同等次数的随机灵活状态续排作对照，以检验 C 的收益是否真的来自挑选稀缺状态。推理评价时只用 Actor，不运行这些续排、规则搜索或最优分支选择。

## 4. 本轮冻结配置

权威记录在 `runtime/runs/ppo_v32_counterfactual_durable_20261123_001/protocol.json`。代码入口也沿用 `experiments/ppo_v32_counterfactual_20261122.py` 中的 `CONFIG`。

| 项目 | 配置 |
|---|---|
| 数据 | V3.2：TRAIN 3000 日、DEVELOPMENT 150 日、confirmation 150 日、TEST 300 日 |
| 订单规模/场景 | 60、80、100 单；regular、urgent、high_load；具体配额以封存 manifest 为准 |
| 种子 | 20261122、20261123、20261124 |
| 正式训练 | 每种子每臂 190 次更新；每次 4 个完整日，共享抽样日顺序 |
| 初始化 | 随机初始化；同种子 A/B/C/D 的 Actor/V-Critic 初始权重一致；B/C/D 的 Q 头初始权重一致 |
| GNN | 隐藏维度 128，2 层关系注意力 |
| 奖励 | 每步负拖期 / 720；balance penalty 为 0；完整日训练不在 720 分钟截断 |
| PPO | learning rate 3e-5；gamma 1.0；clip 0.2；4 epochs；entropy 0.01 |
| 批处理 | 有效 transition batch 32；microbatch 2 |
| 其他 | value coefficient 0.5；Q coefficient 1.0；gradient norm clip 0.5；完整分类 KL 门槛 0.02 |
| Q 启用 | 前 10 次更新仅训练 Q、Actor 仍用原优势；第 11 次启用预选状态的 Q 优势 |
| 分支 | 每个选定动作续排 2 次；C 每日最多一个关键状态；C 无关键状态时 D 也不补样 |
| 评估 | 全部正式训练完成后，使用固定 update190；不按 DEVELOPMENT 挑选最佳 checkpoint |
| 实际设备 | NVIDIA GeForce RTX 3050 Ti Laptop GPU，CUDA |

四臂定义：

| 臂 | 方法 | 比较目的 |
|---|---|---|
| A | 原始 V-Critic PPO | 同轮基准 |
| B | 动作 Q-Critic，仅真实路径的 MC 标签 | B 对 A 检验 Q 结构/优势带来的变化 |
| C | B + 稀缺状态配对续排监督 | C 对 B 检验增加分支监督 |
| D | B + 同次数随机灵活状态续排监督 | C 对 D 检验稀缺状态选择是否更有效 |

Q 损失使用 detach 后的动作特征，不反传到共享 GNN/Actor 表征。B/C/D 只在各自预选状态启用基于旧 Q 的中心化动作优势，其他状态沿用 MC 回报减旧 V；不能简化描述成“每一步都用 Q”。

预算原始 started_epoch 为 `1795367983.0808308`，不曾重置；wall_hours 从 96 改为 144，留出最后 8 小时作训练后的安全余量。预算修改记录在 `budget_amendment_20261123.json`，没有改变算法、数据、种子或既有模型。

正式训练最后提交时间：2026-11-26 09:58:30 左右；整体完成时间：2026-11-26 13:29:58（北京时间）。整体约 84.17 小时，其中最终 DEVELOPMENT 顺序评价约 3.52 小时。首次硬件使用和后续不同设备耗时不可直接等同。

## 5. 已得到的结果和解释边界

主指标：150 个日实例的平均“日总拖期分钟”，越低越好；它是每一天所有订单迟到分钟数之和的平均值，不是单个订单平均延误，也不是当天完工时刻。

| seed | A | B | C | D |
|---|---:|---:|---:|---:|
| 20261122 | 2953.38 | 2940.26 | 3002.52 | 3022.20 |
| 20261123 | 3001.02 | 2958.36 | 3188.64 | 2860.24 |
| 20261124 | 2934.47 | 2978.80 | 2885.42 | 2819.19 |
| 三种子均值 | 2962.96 | 2959.14 | 3025.53 | 2900.54 |

- C 比 B 增加 66.39 分钟/日（约差 2.24%），比 D 增加 124.98 分钟/日（约差 4.31%）。目前不支持稀缺门控机制的预期优势。
- D 比同轮 A 平均少 62.41 分钟/日（约改善 2.11%），但种子间不一致；仅 3 个种子不能作强统计主张。150 天不能冒充 150 个独立训练种子。
- 所有 12 份评价的 within_720 为 150/150。按时完工与无订单迟到是两个不同概念。
- 本包 `historical_comparison/ppo_v32_20261113/` 保留之前的单种子 V3.2 结果：训练到 190 次，使用 18 个 DEVELOPMENT 日选出 update120，最终同一组 150 日均值为 2957.49。旧 seed 为 20261113。
- D 比旧模型的描述性均值低约 1.93%，C 高约 2.30%；旧实验选点方式和种子不同，不能把这个跨轮差值当作方法改进的因果证据。
- 同一 150 日上旧参考规则均值：EDD 3044.97、ECT 4301.58、min_slack 3379.13。DEVELOPMENT 已用于方法开发，不能当作独立 TEST。

## 6. 包内结构和分类

```text
project of ppo and gnn/
├─ README_复现与智能体交接.md          本交接说明，优先阅读
├─ CONTENTS.json                       包范围、来源、体积统计
├─ SHA256SUMS.json                     包内逐文件大小和 SHA-256
├─ tools/
│  ├─ verify_package.py                标准库校验压缩包解压后的文件和哈希
│  └─ audit_results.py                 只读审计配置、日志、逐日结果，可选核对模型
├─ environment/                       原运行环境的版本清单与记录
├─ audit/                             打包前完成性审计和源身份记录
├─ vehicle_task_rl_v2/
│  ├─ src/vehicle_task_rl/             算法、环境、图、模型及复用模块
│  ├─ experiments/                    具体实验入口（含历史入口，勿批量运行）
│  ├─ scripts/                        数据、训练与评估工具（部分属于旧版）
│  ├─ tests/                          测试代码（部分测试需旧数据或外部文件）
│  ├─ configs/                        配置（部分属于旧版）
│  ├─ docs/                           选入的当前设计与计划
│  ├─ data/synthetic/real_templates_day_v32_20261113/
│  │                                  完整、原样封存的 V3.2 数据
│  ├─ README.md                       原项目历史 README，主要描述 V2
│  ├─ pyproject.toml
│  └─ requirements.txt
├─ runtime/runs/
│  ├─ ppo_v32_counterfactual_durable_20261123_001/
│  │  ├─ protocol.json                权威冻结配置、数据和源身份
│  │  ├─ checkpoints/seed-*/          每种子四臂完整模型/优化器/RNG
│  │  ├─ formal_updates.jsonl         2280 行正式更新日志
│  │  ├─ development/                12 份、每份 150 日的结果
│  │  ├─ summary.json                 最终汇总
│  │  └─ 其他状态、预算和 watchdog 文件
│  ├─ ppo_v32_counterfactual_20261122_001/
│  │                                  之前的筛查及中止运行，只作来源证据
│  └─ *.log                           原运行 stdout/stderr 与启动日志
└─ historical_comparison/ppo_v32_20261113/
                                       上一轮 V3.2 模型、协议与结果
```

`latest.pt` 和 `previous.pt` 在本轮 durable 实现中是同一次提交的两个字节独立镜像，**不要把 previous.pt 理解成上一次 update 的模型**。每个文件内部含 ABCD 四臂，而不是一个文件只对应一臂。

`progress.json` 只在训练提交时更新，结束后可能仍显示 training/update190。最终状态以 `campaign_state.json` 和 `summary.json` 为准。

## 7. 代码导航：图在哪里，训练在哪里

以下路径相对 `vehicle_task_rl_v2/`：

| 文件 | 作用 |
|---|---|
| `src/vehicle_task_rl/domain.py` | 车辆、订单、日实例等数据类型 |
| `src/vehicle_task_rl/env/scheduling.py` | 车辆末尾追加调度、合法动作、状态转移、时间/奖励计算 |
| `src/vehicle_task_rl/graph/state_graph.py` | 基础车辆/订单节点、候选边和订单后继边构建 |
| `src/vehicle_task_rl/rebuild/v3_graph.py` | 当前图建模入口；全合法动作、兼容后继关系、资源竞争与时间压力特征 |
| `src/vehicle_task_rl/rebuild/v3_model.py` | 当前两层关系注意力 GNN、Actor、普通 V-Critic；上下文与显式计数汇总 |
| `src/vehicle_task_rl/rebuild/v32_action_critic.py` | 增加 detach 的动作 Q 头；正常 forward 仍走纯 Actor/V 路径 |
| `src/vehicle_task_rl/rebuild/v32_counterfactual_branch.py` | 稀缺/随机状态选择、配对前缀重放与完整日续排 |
| `src/vehicle_task_rl/rebuild/v32_counterfactual_ppo.py` | 本轮采样、Q 优势、PPO 和 Q 更新 |
| `src/vehicle_task_rl/rebuild/v3_micro_ppo.py` | 复用的回报、分类 KL 和原始 PPO 更新基础 |
| `src/vehicle_task_rl/rebuild/v32_counterfactual_run.py` | 匹配四臂初始化、TRAIN-only 筛查门禁、纯 Actor 贪心评价 |
| `src/vehicle_task_rl/rebuild/v32_durable_state.py` | 原子四臂检查点、优化器/RNG 恢复、日志连续性和独占锁 |
| `src/vehicle_task_rl/rebuild/v32_reader.py` | 根据封存 manifest 校验和读取队列；TEST 默认拒绝 |
| `src/vehicle_task_rl/rebuild/v32_main.py`、`v32_transform.py` | V3.2 数据生成、容量/交期变换和封存逻辑；不是训练入口 |
| `experiments/ppo_v32_counterfactual_durable_20261123.py` | **本轮正式训练总入口**；从筛查证据进入三种子四臂训练，完成后统一评价 |
| `experiments/ppo_v32_counterfactual_20261122.py` | CONFIG、公共函数及原筛查入口；被 durable 入口 import |
| `experiments/ppo_v32_train_20261113.py` | 上一轮单种子 V3.2 原 PPO 入口，也在本轮源身份清单内 |
| `experiments/launch_v32_durable_20261123.ps1`、`watch_v32_durable_20261123.ps1` | 历史 96 小时启动/托管脚本；不应用于恢复已完成实验 |
| `runtime/runs/.../watch_amended_144h.ps1` | 本轮审计后的 144 小时 watchdog 原件，含原电脑绝对路径 |

注意：`graph/`、`models/`、`algorithms/`、`training/` 下也有旧流程。不要仅凭文件名 `ppo.py` 或 `actor_critic.py` 判定它就是当前 V3.2 使用的实现；应沿正式入口的 import 追踪。

## 8. 怎么验证这份包

解压到一个新目录，在包的最外层执行以下只读命令。它们不会启动训练或打开 TEST/confirmation 实例。

```powershell
python tools/verify_package.py
python tools/audit_results.py
```

第一条只依赖 Python 标准库，逐文件核对清单、大小和 SHA-256；数据实例仅按字节校验。第二条核对冻结源/数据清单、三种子四臂日志、完成状态、12 份 DEVELOPMENT 结果、预算、旧比较口径，并重算汇总。

在兼容的 PyTorch 环境下，还可用 CPU 核对检查点内四臂、模型张量有限性和 model_sha：

```powershell
python tools/audit_results.py --check-checkpoints
```

这会加载本包中可信来源的 `.pt` 模型；只加载模型，不加载数据实例、不执行模型推理。不要对未知来源的 pickle/torch checkpoint 使用同类加载方式。

`audit/original_audit.json` 是打包时真实运行的审计结果。校验通过仅说明材料身份和已保存结果一致，不等于在另一设备从头训练已复现同一数值。

原项目 Git 的 HEAD 无法解析为提交，因此本包不提供可用的 Git commit ID；版本身份以 `protocol.json` 中 85 个源文件的哈希和整体 `source_sha` 为准。具体诊断保留在 `CONTENTS.json`。

## 9. 环境和迁移说明

原正式环境：Windows、Python 3.12.14、NumPy 1.26.4、PyTorch 2.14.1+cu126、CUDA runtime 12.6、RTX 3050 Ti Laptop GPU。完整版本清单见 `environment/pip-freeze-original.txt`；`requirements-runtime-portable.txt` 将原电脑本地 wheel 地址换成版本声明，**没有保证该构建可从默认软件源直接获得**。

原基础 `requirements.txt` / `pyproject.toml` 没有完整声明本轮 PyTorch 构建，应结合 environment 和 protocol 使用。包内不含虚拟环境、GPU 驱动、CUDA 缓存或 2.6 GB 的原 PyTorch wheel。原本地 wheel 的名称/哈希记录在环境清单中；目标设备应从可信来源安装兼容构建。

代码全部保持原字节，历史绝对路径保持不变以便审计。原 C 盘代码位于 `C:\Users\Administrator\Documents\Codex\2026-09-21\new-chat\vehicle_task_rl_v2`；原 D 盘产物位于 `D:\vehicle_task_rl_v2_runtime\runs`。包内将两处映射为 `vehicle_task_rl_v2/` 和 `runtime/runs/`，未自动修改封存协议里的绝对路径。

正式 runner 包含 D 盘要求、screen 父目录名/身份要求、CUDA 要求及源哈希检查。直接从任意新路径运行历史 watchdog 不等于可移植启动方案。先完成只读校验、资源评估，再在用户授权的新实验目录中制定适配方案；不要修改封存源后还声称与原 source_sha 完全一致。跨操作系统、PyTorch/CUDA 或 GPU 变化也可能影响确定性，不能保证逐位相同。

包内测试包含历史测试，有些需要未打包的旧数据/原始文件。因此不承诺整个历史测试目录在任意新机器上全绿。可在准备好环境后选跑当前纯单元测试，例如 `test_v32_action_critic.py`、`test_v32_counterfactual_branch.py`、`test_v32_counterfactual_ppo.py`、`test_v32_durable_state.py`；本次打包未启动新训练或重算整套推理。

## 10. 复现范围和未包含内容

本包支持基于**已有封存 V3.2 数据**审计本轮、读取模型，并为获授权的后续复现准备代码与输入；它不是整个项目磁盘的全量镜像。

未包含：`.git`、虚拟环境、`.deps`、所有缓存、pytest 临时树、庞大 diagnostics 副本、全部历史数据集、全部历史训练产物、外部原始 Excel/地图及从来源开始重建数据所需的完整上游链。V3.2 生成代码包含在内，但其独立重建需要未全部打包的 V3.1 和历史来源资产，不能声称单凭此包已实现从原始业务文件端到端重建。

现有 V3.2 数据本身已完整打包，保持原 manifest、归一化和实例；不用重新生成数据才能审计本轮或开展基于该数据的复现。旧筛查目录中的 `formal/` 是历史不完整运行的取证材料，不应当作本轮恢复源。

## 11. 给接手智能体的建议阅读顺序

1. 本文和 `audit/original_audit.json`，先理解状态、结果和边界。
2. 正式 run 的 `protocol.json`、`summary.json`、预算修正记录。
3. `domain.py` → `scheduling.py` → `v3_graph.py` → `v3_model.py`。
4. `v32_action_critic.py` → `v32_counterfactual_branch.py` → `v32_counterfactual_ppo.py`。
5. 正式 durable 入口与 `v32_durable_state.py`，理解实验组织与恢复机制。
6. 最后读 `docs/superpowers/specs/` 和 `plans/` 中的设计历史。它们有“待批准/未运行”等当时状态文字，当前完成状态以本包 run 记录为准；设计文档也可能包含尚未实现或未报告的目标指标，不能把目标当作已有结果。

后续适合先做只读诊断：解释 C 为何不优于 B/D、检查 Q 校准和训练覆盖、分场景/种子看一致性，并明确哪些分析是看过 DEVELOPMENT 后提出的探索性分析。新实验方案与算力安排应另行冻结和获得用户授权。
