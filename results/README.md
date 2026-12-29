# 数据表说明

CSV 使用带 BOM 的 UTF-8，压缩文件采用 gzip。可直接使用 `pandas.read_csv("results/test_episodes.csv.gz")`。比例和差值在数据文件中均使用原始数值，报告展示百分数和百分点。一个模型与环境组合称为一项。请将任务编号作为文本读取，尤其是 WebShop 的数字型编号。

## 数据单元

- `model` 区分 4b 与 8b，`env` 为 alfworld、sciworld 或 webshop。训练表的一个独立运行由 `model, env, arm, seed` 标识。
- `arm` 为 base（原版，种子列为空）、baseline（普通 GRPO）、self（自主选点）或 reference（32B 参考选点）。`deferral/` 下的 deferred 是补充对照，它沿用自主组暂缓名单并清空所有前缀。
- `task_id` 表示房间及任务实例、科学实验与变体的组合或购物指令编号，只在同一环境内唯一。同一张清单在各方案和种子间重复使用。不要将不同种子视作独立的新题。
- `part=test` 是主测试集，`part=extended` 是补充的 1,579 道 ScienceWorld 题。汇总的 `population=main` 仅含 test，`population=full` 将 test 和 extended 各取一次。主表、六项等权平均只用 main。训练与评测按不同目录隔离。
- `success` 在逐条记录中为 0 或 1，要求终止且原环境得分等于 1。在汇总表中为成功率。`reward` 保留部分得分及负分。`at_limit` 表示到达外层动作上限，原环境未终止。

## 测试与统计

- `primary.json` 在补充评测全部产生之前单独保存了六项主比较。只使用 `part=test` 的 17,480 条记录。执行 `python -m scripts.reproduce --primary-only` 可在 CPU 上重算三个方案的差值和区间。完整复算还会将该文件与含 ScienceWorld 补充集的汇总逐项交叉检查。
- `alf_events.csv.gz` 保存 ALFWorld 主测试中模拟器对拿取、清洗、加热和冷却的确认步骤与原文。编号从 1 开始，0 代表未发生。逐条对照测试记录得到 `alf_outcomes.csv`。范围 `all` 含 134 题，`tool` 是其中需处理物品的 75 题，`other` 为其余 59 题。各列依次计未拿到目标、拿到但未完成处理、处理后未成功、其余题拿到后未成功和最终成功。按题和种子计数，原版每题只跑一次。
- `alf_discordant.csv` 仅计普通与自主中只有一方成功的配对，列出另一方停下的位置。该项分析在主表产生后补充。解压轨迹包后，使用 `python -m scripts.alf_outcomes --verify --raw` 从完整观察重新核对每次确认，不加 `--raw` 则使用随附的确认记录复算。

| 文件 | 口径 |
|---|---|
| test_episodes.csv.gz | 一行对应一条独立从零步开始的模型测试轨迹。保留任务分层、成败、原生回报、步数、生成量与是否抵达指定环境标记 |
| test_by_seed.csv | 一个模型、环境、方案、种子与测试范围一行。wins 是成功题数，n 是题数，family_balanced_success 先算各类型成功率再让类型等权 |
| success.csv | 每个测试范围下的方案均值。low、high、seed_sd 是训练种子间范围和样本标准差，原版只有一次评测 |
| contrasts.csv | first 减 second。ci 固定种子、在层内重抽配对任务。joint_ci 同时重抽配对种子与任务。seed_range 是各种子差值范围，leave_one 是逐个剔除分层后的差值范围 |
| paired.csv | 每个训练种子对应的配对胜负题数。wins 为仅 first 成功，losses 为仅 second 成功，tied 含同成和同败。mcnemar_exact 为仅对不一致题进行的双侧精确二项检验，未做多重校正 |
| families.csv、families.json | 保留全部任务类型或商品类别的分项结果。类型内各题等权，种子等权。每一列 wins 为所有对应种子合计值，原版仅有一次记录 |
| clustered.json | 补充的整组重采样区间，ALFWorld 同目录、ScienceWorld 同类型、WebShop 同商品作为抽样单位，保留主表的逐题点估计 |
| summary.json | 主表、分种子表、训练汇总、分段及六项宏平均。macro 中 left、right 和 delta 先各算六项，再等权平均 |

## 准备、课程与更新

| 文件 | 口径 |
|---|---|
| initial.csv | 一个模型与环境一行。初始四次尝试的轨迹、题目分布和生成量。selector 列只涉及参考组。cached 是命中的输入前缀 token 数 |
| selection.csv | 每个选点方案有独立的候选、回放、试做、可解性验证、采用和推迟计数。recovered 要求原题四次全败，failed_source 也包含在有成有败题里来自一条失败轨迹的候选 |
| task_starts.csv | 每题每种选法一行。depth=0 为未采用中途起点，deferred=1 为暂缓题。label 是来源位置。immediate_pairs 只计首步不同且回报不同的无序对 |
| examples.json | 训练前的 4B 实例，含原始尝试、接手前可见观察及每次试做的新动作。内容不作为测试输入 |
| training.csv | 每次训练的生成量、激活组数、更新步数、事件、训练用时及适配器参数摘要。full_group_tokens 包含完整组中的零优势轨迹。signal_tokens 只计优势非零的新动作 token。dropped_tokens 是残组的实际生成量 |
| learning_curve.csv | 每次训练分十段。按每批开始时已用生成量划段，记录分子分母。不能将阶段内的训练得分直接解释为未见测试得分 |
| updates.csv.gz | 一行对应一个在线采样批，含用量起止、学习率、是否更新、裁剪前梯度范数、回放与课程事件。没有信号的批仍保留。batch_splits 和 last_slot_rebuilds 只涉及生成缓存的拆分与重建，不改变 GRPO 分组 |
| train_episodes.csv.gz | 每条训练轨迹一行，含残组。按运行标识加 iteration、group_in_batch、member 唯一定位。start 是已回放步数，after 是本组结束后的深度。complete_group 为 0 时没有优势。final 表示最后阶段强制从头。该列为 0 的组也可能从头出发 |
| exposure.csv、exposure.json | 按相同的预选位置统计练习。每次运行分别以自主与参考组选点作参照。cohort 分全部、首步差异和初始全败。phase 分全程、允许回放的阶段和强制从头的末段。不能跨这些范围求和 |
| adapter_index.csv | 基础模型标识与固定修订、适配器相对路径、参数数目、文件和参数的校验值。state_digest 按参数名和原始张量内容计算，与序列化文件的 SHA-256 含义不同 |

## 验证与成本

`audit.json` 来自逐批原始记录复核。验证每次模型输出的命令、状态和接手深度、组内优势、token 掩码、优化器更新、训练预算、测试重置与适配器的对应关系。`simulator_checks.json` 记录独立的训练前轨迹、最终选中位置及重置检查。`evaluation_replays.csv` 和同名 JSON 仅用于检查模拟器重复执行日志动作时的稳定性，这些复查没有重新调用模型，不计入模型测试成绩。

`evaluation_replay_episodes.csv.gz` 包含每条固定动作回放的原步数、实际执行步数、首次出现差异的步号及字段，并标记最终得分和成败是否变化。若首次差异包含观察文本，且原始观察有以数字和冒号开头的选项行，则标记 `numbered_menu`。若原轨迹下一步还选择了数字，则标记 `numeric_reply`。这些字段是定位 ScienceWorld 差异的辅助线索，不假设菜单顺序是唯一原因。可用模型、环境、方案、种子、分区与任务编号关联 `test_episodes.csv.gz`。

`resources.json` 和 `evaluation_costs.csv` 汇总计算时间、测试动作数及生成量。秒数按独占一张 GPU 的作业累计，包含环境等待。四卡并行时的实际经过时间另计。初始采样、提名和试做跨训练种子复用，按实际执行一次计费。准备、测试、验证的 token 不计入训练生成预算。补充对照表若含原版、自主或普通组结果，均复用主表中相同种子和任务的原始评测。

`execution.csv` 与 `execution.json` 从本地调度日志核对设备编号、UTC 起止时间、已提交的训练 token 和各研究阶段的历时。只统计训练与评测作业。分配时间包括载入、保存、等待模拟器和进程退出，不等于 GPU 核心忙碌时间。准备阶段既有单独发起的进程也有调度器接管的进程，按前述阶段表中的实测开销单列。

完整方法见[实验协议](../docs/protocol.md)和[补充检查](../docs/mechanism.md)。

## 可重复性

- `environment.json` 记录实际使用的硬件型号、显存、训练和选点软件、模拟器与数据校验值。新装依赖清单在项目根目录的 `requirements/`。
- `decoder_check.json` 按模型、环境、权重与轨迹来源区分增量解码和 Transformers 整段计算的结果。两种路径每次都看到完全相同的已有 token。每条新命令的第一个 token 单独汇总。KL 以整段计算的分布为参照，温度与训练一致，单位为 nat。
- `cache_recovery.json` 对照 WebShop 4B 普通组首个种子的第 18 号采样批。各卡分别使用 296 页与 512 页重新采样，same_across_allocations 是同一张卡两次完整轨迹一致的条数。exact_rows 是与已提交训练轨迹一致的条数。fixed 为另一项检查，按固定命令重放第 17 号批，在 173 页缓存上触发重建。new_tokens_before_rebuild 是复查时重建前的实测生成量。原先两次中断没有保存未提交的轨迹，不能将复查数视为失败进程的直接计数。
- `stability/` 如有，表示让同一权重在新的模拟器进程中重新做题。它与 `evaluation_replays.csv` 中固定命令的回放检查分开。`episodes.csv.gz` 每行将两轮结果一一配对，`first_step=0` 表示整条一致。`first_difference` 为最早出现的不同项，`actions_changed`、`reward_changed` 与 `success_changed` 可以同时发生。`effects.csv` 以两轮各自的自主减普通差值为基础，`change` 为第二轮减第一轮。
- 复测的 `stability/summary.json` 中，`main_macro` 仅在全部六项主测试复测完成时给出，沿用六项等权。ScienceWorld 的完整测试集与主测试有重合，未再次计入平均。
- `deferral/` 中的 `training.csv`、训练轨迹和适配器仅含只推迟方案。`success.csv` 与 `contrasts.csv` 从主表复用同种子的普通和自主方案，实现逐题配对。该目录的资源和复查计数不重复计入主实验。

运行 `bash scripts/verify_results.sh` 可对照数字表、逐题与逐批记录以及各项区间。若需原始命令、可见观察及精确 token ID，请使用项目说明中的 `scripts.trace` 工具和单独的轨迹包。

## 已采用起点的后续访问

`handoff_visits.csv.gz` 每行对应一个方案选中的某题位置在一个训练种子下的记录。共有 619 × 3 行。`at_selected` 为原选中深度的完整组数，`signal_at_selected` 为其中回报有差异的组数。`earlier` 表示允许回放时从更早处接手，`final_origin` 单列强制从头阶段。`advances_to_origin` 要求连续全胜规则实际把深度降到零。`origins_after_advance` 则要求在末段之前确实访问了该零步位置。

`handoffs.csv` 与 `handoffs.json` 按选点组与条件给出计数。以 `_positions` 结尾的数值是至少出现一次此情况的位置与种子组合数，以 `_groups` 结尾的是事件所在组数。条件同时包含全体、试做全胜或部分成功、只产生部分得分差异、首步分歧及初始全败，不可直接相加。`course_example.json` 记录首次实际退回对应题目的所有完整组及接手后第一步。

- 其中 `first_contrast`、`same_first`、`all_probes_win` 三行单独构成一个互斥划分，依次表示试做的首步与回报均有分歧、首步相同而回报有差异、四次全胜。三个子集的各项计数之和等于 `all`。这个拆分是主表产生后的描述性检查。
- `train_episodes.csv.gz` 中的 `first_action_class` 按组内实际交给环境的第一条新命令编码。相同命令编号相同，按出现顺序从 0 开始，每组重置，残组留空。`immediate_at_selected` 为原选中深度有首步与回报同时不同的组数。`immediate_first_visit` 和 `signal_first_visit` 分别限于该处第一次完整训练组的首步分歧和回报差。准备期的 `first_contrast` 来自试做。
- `baseline_attempts` 是对应普通组在末段之前独立尝试此题的轨迹数。`baseline_hits` 要求抵达相同可见历史再做新选择，`baseline_wins` 只统计这些命中轨迹的成功数。`baseline_access` 将三项依次区分为未抽到题、做过但未命中、命中但均失败、命中且有成功。汇总表中对应 `baseline_` 开头的四行互斥。

## 交付文件完整性

`archives.sha256` 记录独立交付的大文件压缩包的 SHA-256。各包内也有逐文件校验清单。训练权重可以直接对照 `adapter_index.csv` 中的 `weights_sha256` 和 `config_sha256`，无需依赖相同的 ZIP 实现。原始基座、优化器状态和开发调试结果未作为正式适配器发布。
