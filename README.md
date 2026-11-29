# Project of PPO and GNN

车辆—订单调度的 GNN + PPO 项目，以及已完成的 V3.2 四臂反事实 Critic 实验复现材料。

## 从哪里开始

请先阅读 **[复现与智能体交接说明](reproduction/README_复现与智能体交接.md)**，其中包含研究问题、算法思路、文件分类、图建模和训练入口、实验配置、结果、复现边界及迁移说明。

- [正式实验配置](reproduction/runtime/runs/ppo_v32_counterfactual_durable_20261123_001/protocol.json)
- [最终结果](reproduction/runtime/runs/ppo_v32_counterfactual_durable_20261123_001/summary.json)
- [打包前审计](reproduction/audit/original_audit.json)
- [材料清单](reproduction/CONTENTS.json)
- [逐文件 SHA-256](reproduction/SHA256SUMS.json)

2026-11-29 新增：[原始外高桥 10—12 月分派记录、订单/车辆模板及两份构建说明](source_materials/README.md)。该补充只在当前仓库中，旧版完整复现 ZIP 未改动。

同日补充：[路网原始数据与计算说明](source_materials/road_network/README.md)，含地点坐标、道路连接和车辆停车区配置。

## 下载完整材料

**直接下载：[完整复现材料 ZIP（约 417 MB）](https://github.com/w2528298635-eng/project-of-ppo-and-gnn/releases/download/reproduction-2026-11-28/project-of-ppo-and-gnn.zip)**

该附件包含完整模型和数据，解压后即可先阅读中文交接文档。ZIP SHA-256：`8c9f41c75db57ec41aedcf2e7d8f27f8b84fe952a8cb6a433a81a8cc9bb2fc81`。

模型 `.pt` 文件通过 Git LFS 保存。需要预先安装 Git 和 Git LFS，然后运行：

```shell
git lfs install
git clone https://github.com/w2528298635-eng/project-of-ppo-and-gnn.git
cd project-of-ppo-and-gnn
git lfs pull
```

模型文件取回后，可以运行只读校验：

```shell
python reproduction/tools/verify_package.py
python reproduction/tools/audit_results.py
```

在兼容的 PyTorch 环境中，还可以核对检查点内的四臂模型：

```shell
python reproduction/tools/audit_results.py --check-checkpoints
```

第一条校验只依赖 Python 标准库。以上命令不启动训练，也不对 TEST/confirmation 实例进行反序列化或模型评价。

GitHub 网页的 Download ZIP 未必包含已展开的 LFS 模型内容。需要完整材料时，优先使用以上 Git + Git LFS 克隆方式；如校验报告 `.pt` 文件大小不符，请先执行 `git lfs pull`。

## 当前实验结果

3 个随机种子 × 4 臂 × 每臂 190 次更新，2280 行训练记录。每个模型在同一组 150 个 DEVELOPMENT 日上评价，全部完整完成且在 720 分钟内完工。

| 方法 | 三种子平均日总拖期，分钟（越低越好） |
|---|---:|
| A：原始 V-Critic PPO | 2962.96 |
| B：事实 MC 标签的动作 Q-Critic | 2959.14 |
| C：B + 稀缺状态配对续排监督 | 3025.53 |
| D：B + 同次数随机状态续排监督 | 2900.54 |

主候选 C 未显示预期优势。D 均值最低，但仅有 3 个种子，不能据此宣称稳定优越性。DEVELOPMENT 已用于方法开发；本轮没有读取 TEST/confirmation 进行训练或模型评价。

## 仓库内容与边界

`reproduction/` 原样保存已校验的桌面复现包文件，含代码、完整封存 V3.2 数据、模型、日志、逐日评价、前期筛查和上一轮可比实验。Git 属性禁止自动换行转换，以保留源文件哈希。

本仓库是基于已有封存 V3.2 数据的复现材料，不包含整个历史磁盘、虚拟环境、缓存、完整上游业务文件或所有历史数据集。环境版本记录在 [environment](reproduction/environment/)；原始运行脚本含原电脑的绝对路径，迁移时请遵循交接说明。

公开发布允许其他账户访问、克隆和下载。当前未添加开源许可证；不能仅因仓库公开就推定任何第三方来源材料拥有额外再许可权。

下一轮训练前应先评估实验规模、算力、时间和预算，并取得项目所有者对新训练的授权。不要直接重启已经完成的历史实验或自动打开保留评价集。
