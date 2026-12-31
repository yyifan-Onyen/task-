# TTE 实验与复现指南

[中文论文](../../paper/TTE.pdf) · [可编辑稿](../../paper/TTE.docx) · [英文论文](../../paper/TTE-ACL.pdf) · [离线结果页](index.html) · [四项实验总结](../../docs/experiment/2026-12-31-tte-summary.md) · [English replication guide](REPLICATION.md)

[研究问题](../../GOAL.md) · [实验约定与补充时间](protocol.md) · [实验记录](../../docs/experiment/README.md) · [六模型与采样设置](manifest.json)

TTE 在一组已验证可执行的改法中选择一项。给定一道购物题，可以收紧价格，要求标题中出现词组，或者指定选项。目标是让相应模型在独立复测中有约一半的成功机会。研究单位为原题，原题下的改法、重复作答和模型共享同一抽样单位。

## 先看哪份文件

下载 [index.html](index.html) 后用浏览器打开，可按环境、留出方式、目标模型和校准对数查看偏差、适中比例、预测误差、逐项开销与模型相关。所有数值都存在该文件中。要追到某一道题，先用 `ENV-choices.csv` 中的原题标识、模型和改法下标查 `ENV-menus.json.gz` 与复测记录。

[逐题结果](cases.html)可切换中英文，在 32 对校准的预算下检查全部 300 道原题及 5,000 个改法。默认打开论文的购物题 5832，切换到家务即定位到第 14 号楼层图的苹果题。选择任意改法可比较六个目标的原题、改题复测成绩和预测，展开完整指令可直接复制。试做标记只出现在对应对照实际使用的候选上。其余首轮成绩用于离线核对。

给其他模型使用时可单独分发[无成绩任务包](TASKS.md)。在轻量环境里运行 `.venv-tte/bin/python -m scripts.tte_pack TTE-tasks.zip --tasks` 即可导出。包内含 5,000 个改法及 378,000 条冻结选择。32 对预算下，按原设计的结构版、另加原题成绩的版本、共享排序试做各有单独文件。导出程序只使用复测前已有的菜单、划分、预测和选择锁，省去成绩、预测值与参考路径。

下表中 `ENV` 取 `web` 或 `alf`。所有编号从零开始。模型代号 `q4 / q8` 是 Qwen3 4B 和 8B，`l3 / l8` 是 Llama 3.2 3B 和 3.1 8B，`g4 / g12` 是 Gemma 3 4B 和 12B。主实验的推理模型冻结，不用 LoRA。先导 `pilot.json` 单列以前的两模型 LoRA 数据。

| 文件 | 用途 |
|---|---|
| `ENV-inventory.json`、`ENV-screen.json` | 题库构成和筛选流水。筛选值为空表示未通过，有值为完整候选记录的摘要 |
| `ENV-rebuild.json` | 从空目录重新生成全部候选后逐份核对的计数与筛选清单摘要。对另一份候选目录运行 `tgte.tte_inventory ENV --compare 目录` 可检查 |
| `ENV-menus.json.gz`、`ENV-split.json` | 以原题标识为键的菜单、参考路径、可解性检查摘要及五个原题块 |
| `ENV-verification.json`、`web-review.json` | 参考路径和违规反例复核，以及 60 道购物题的见证商品语义抽查 |
| `web-evidence.json.gz` | 仅用于离线复核实际订单。按原题和商品存最高标价与三个字段中相关词的次序，不包含得分或预测 |
| `ENV-base.json`、`ENV-table.json` | 选题前原题和改题作答。矩阵按模型、原题、菜单下标排列 |
| `ENV-predictions.json.gz`、`ENV-lock.json` | 各折预测、排序、选题、模型表示和逐项成本，以及首轮面板和选择的摘要 |
| `ENV-stress-lock.json.gz`、`ENV-restricted.json` | 另 20 个校准顺序、完整菜单试做选择，以及限购数据独立拟合校验 |
| `ENV-rebase.json`、`ENV-retest.json` | 选择后独立种子重测的原题和改题。四个阶段各有同名前缀的 `-replay.json` |
| `ENV-base-results.json`、`ENV-transfer.json` | 原题能力、15 对相关、同题改法秩次、无方差数量、全错比例、分半与复测可靠性 |
| `ENV-effects.json` | 拆分同题内可重复差异与测量噪声，比较保留或抹平改法预测的误差，分编辑类型分析 |
| `ENV-reference.json` | 复测后的诊断。以恒报零分为参照，把整张菜单的平均绝对误差分解为复测全错与有成功两个部分，分母均为全部改法 |
| `ENV-coverage.json` | 有效模型对数量、全错与无适中版本的菜单比例，以及按目标原题成绩分组的探索性诊断 |
| `alf-阶段-commands.json`、`alf-阶段-actions.json` | 事后核对家务指令与反馈。按模型和原题计数，另列收到无效反馈、取物命令缺少来源、拿到目标物品等比例。策略不使用这些数据 |
| `ENV-results.json` | 各方法、模型和预算的主指标、辅助指标、预测误差、配对差值、区间和成本 |
| `ENV-summary.csv` | 可用表格软件打开的长表。每行对应一种留出方式、目标、预算、方法和指标。另列开销、区间与两种增量方法的配对差值 |
| `ENV-costs.json` | 补充的配对比较和 10,000 次按原题重抽中首次达标成本的分布，含所有预算均未达标的次数 |
| `ENV-decisions.json` | 选中改法的复测成功次数分布，两个方法选中相同改法、更接近目标、更偏离和更换后等距的次数，另有扣除八次采样噪声的平方偏差 |
| `ENV-agent.svg`、`ENV-family.svg` | 每折目标作答数与难度偏差的关系，另绘 TTE 与仅目标训练、共享排序试做的配对差值 |
| `ENV-robust.json` | 替代校准顺序、均匀随机期望、完整菜单试做、题目与商品重合、语义筛查和楼层图重采样 |
| `ENV-choices.csv` | 每个留出方式、目标、原题、校准预算及方法的改法下标、复测成功次数、偏差和适中标志 |
| `ENV-tasks.jsonl.gz` | 32 对校准时 TTE 选出的任务。含指令、改法、首轮预测及独立复测成绩。相同任务可被不同模型或留出方式选中 |
| `audit.json` | 全部作答、唯一种子、运行设备、输入输出 token、动作数、独立回放和导出结果交叉核对 |
| `sampling.json` | 从原始批次独立核对作答与逐步生成种子、输入截断、最长输入及输出达到长度上限的次数，按模型列出 |
| [replication.json](replication.json) | [交付复核](../../docs/experiment/2026-12-31-tte-replication.md)检查的五条复算路径、第二次全量原生回放、任务导出、测试计数与论文和轨迹包摘要 |

### 还原单条作答

每个分数为一个 0 到 255 的整数，最低位对应第 0 次作答。原题长度为 1，改题长度等于菜单宽度。下面的例子使用 Python 3.11 标准库，在仓库顶层可以直接运行。

```python
import gzip, json
from pathlib import Path

root = Path("results/tte")
with gzip.open(root / "web-tasks.jsonl.gz", "rt") as f:
    task = next(row for row in map(json.loads, f) if row["holdout"] == "family")
panel = json.loads((root / "web-retest.json").read_text())
masks = panel["policies"][task["agent"]]["masks"]
mask = masks[task["parent"]][task["j"]]
answers = [(mask >> i) & 1 for i in range(8)]
assert sum(answers) == task["wins"]
print(task["instruction"], task["predicted"], answers)
```

`results.json` 一类文件中的 `agent` 表示逐个留出，`family` 表示整族留出。`budgets → 32 → macro → tte → deviation` 是按原题配对、六模型等权平均的主估计。`macro` 可换为任意模型代号。`point` 为点估计，`ci95` 为百分位区间。每行的 `tte_minus` 为 TTE 减该行，`structural_minus` 为只用原题和改法结构学增量的版本减该行。偏差与预测误差的负差值有利于被减数，适中比例的正差值有利于被减数。

## 分组、信息和成本

每个测试块只出现一次，循环使用下一个块校准，其余三块训练源模型。购物每折为 120、40、40 道，家务为 60、20、20 道。家务中的楼层图不跨块。留出与目标同族的两个模型时，四个外族模型进入源池。逐个留出时，另五个模型进入源池。每个源函数只接收自己的训练题标签。目标校准只见到当前前缀的改题和相应原题。下一折重新拟合，不能跨折继承参数。

| 方法标识 | 输入和选择方式 |
|---|---|
| `tte` | 以结构和本模型原题成功率拟合增量。固定源均值与两个差异方向，用校准对估两个坐标 |
| `structural` | 共享函数与差异方向只接收原题和改法的结构，目标原题成绩用于校准残差及最终相减 |
| `shared`、`structural_shared` | 相应增量模型的坐标固定为零 |
| `unshared`、`structural_unshared` | 相应增量模型的共享项固定为零，重新估计目标坐标 |
| `absolute` | 原题信息、树容量、表示维数、校准对与 TTE 一致，用改题成功率作标签 |
| `irt` | 带特征的 Rasch 项目反应模型。源成绩估计题目难度函数，目标校准估计标量能力 |
| `target`、`target_delta` | 仅用目标校准数据做岭回归，拟合改后成功率或增量。后者先把拟合增量截到 [0,1]，再从原题分数中减去并截到 [0,1]，因此预报的成绩不会高于原题。零校准均沿用原题成功率 |
| `random`、`parent` | 固定均匀散列次序随机选，或把同一题的所有改法预测为原题分数。两者在同样的平局规则下选题相同 |
| `single_fit`、`mean_fit` | 在训练题上拟合改后成功率后外推。使用固定优先源或所有可用源的平均 |
| `direct`、`source_mean`、`delta_mean` | 额外购买测试题的源成绩，分别搬用一个源的选择、平均源成功率、以目标原题成功率减平均源增量 |
| `probe_random`、`probe_direct`、`probe_mean`、`probe_shared` | 以随机、单源实测、多源实测或共享项排序，再用同一目标开销选取若干候选试做，取试做成功率最接近一半的改法 |

一次作答指从重置环境到停止的一整条轨迹。TTE 每个目标每折的作答数为 8 ×（测试原题数 + 校准改题数 + 校准所覆盖的不同原题数）。在 0、8、16、32、64 对时，购物依次为 320、448、576、832、1,152 次，家务为 160、288、416、576、832 次。独立评测另需 320 或 160 次。源训练按源模型数 × 训练原题数 ×（1 + 每题改法数）× 8 计算。源测试题另计。

`cost_per_fold` 衡量一个模型在一折单独执行该方法的成本。不同方法的固定预算是上限，未花完的部分不记账。试做对照花完同一目标开销。将各个方法或折的成本相加会重复计算同一作答。实际采集包括两轮整张表和原题，见 `physical`。主指标只用第二轮被选改法。完整重测其余版本是为了估计预测误差与采样噪声。设备时长是批次墙钟求和，包括等待环境运行的时间，未计加载模型和另一次 CPU 回放。

`coverage.json` 一类文件中的 `observed_min_deviation` 是所有复测改法偏差的逐题最小值再平均，利用了复测结果，只描述这批读数下能看到的最小偏差。它会受到八次采样和取最小值的影响，不能作为实际策略的成绩。`full_trial` 则使用首轮全部候选作答完成选择，随后独立复测，成本单列。

四个精度门槛和各档预算的策略在复测前已规定。`costs.json` 中各方法之间的额外配对差值、最低达标成本的重抽频数，是看过购物复测结果后增加的描述性分析。它们只读取已经锁定的选择，不再训练或选择策略。`thresholds` 下的 `observed` 为达标的最低实测开销，空值表示实测网格内没有达标点。`draws` 中的 `unreached` 表示某次重抽中所有档位都未达标。缺少的频数键表示零次。这些频数描述样本敏感性，不能解释成以后运行的成功概率。

`decisions.json` 也属于看到购物复测结果后增加的描述性分析。若 A 减 B，`closer` 表示 A 选出的任务在复测中更接近 50%。`changed_tied` 表示不同改法的偏差相同。`deviation_increase` 减 `deviation_reduction` 等于配对平均偏差差值。假设复测为独立同分布的伯努利试验，八次中成功 W 次，用 `(8 × (W/8 − 0.5)² − 0.25) / 7` 估计真实成功率与 0.5 的平方距离。保留可能出现的负估计。这个补充指标不能校正主指标中的绝对值偏差，也不参与选题。

## 不用 GPU 的复核

只用 Python 3.11 标准库的快速检查为 `python3.11 -IS scripts/tte_verify.py`。它不导入训练和统计模块。程序从菜单、分组、首轮成绩和锁定预测重建校准前缀、平局次序、候选分配和各项实际开销。先确认 378,000 个选择，再打开复测成绩，重算 16,520 行点估计与两组配对差。它不重训模型，也不核对区间。

在仓库顶层建立 Python 3.11 环境。下面命令只用已发布的小文件，不需要下载六个模型、购物目录或房间文件。将 `.venv-tte/bin/python` 换成本机等价路径也可以。

```bash
python3.11 -m venv .venv-tte
.venv-tte/bin/python -m pip install -r requirements/tte-offline.txt pytest
source scripts/runtime.sh
export TTE_PYTHON=.venv-tte/bin/python
"$TTE_PYTHON" -m pytest -q tests/test_tte.py
"$TTE_PYTHON" -m tgte.tte_pilot
"$TTE_PYTHON" -m tgte.tte_check
"$TTE_PYTHON" -I scripts/tte_verify_transfer.py
bash scripts/tte.sh report
"$TTE_PYTHON" -m scripts.tte_dashboard
"$TTE_PYTHON" -m scripts.tte_cases
```

`tte_check` 从逐题选择、锁定预测和复测成绩独立重算两张汇总表。按题先算方法之差再重抽，与主分析先重抽再求差互相核对。每个环境各有 8,260 行，核对点估计、95% 区间、两种配对差及其区间，并检查与主统计文件的成本是否一致。未四舍五入的数值容差为 10⁻¹²，CSV 保留十位小数。

`tte_verify_transfer.py` 只依赖 NumPy，直接从八次作答位掩码核对实验一。用整数成功次数重算相关，用每个改法胜过和输给其余改法的次数之差处理并列，用所有改法两两差值的乘积重算可重复的题内变异。核对首轮、复测、合并、分半、同题排序、同分和全错筛查、重测可靠性及变异分解，包含未定义的模型对和重抽结果。购物 1,594 项、家务 1,356 项有定义的点估计与区间均可重算。相同数值可能出现在不同统计项下，项数不表示独立样本量。

`report` 用锁定预测和逐题位掩码重新生成统计、任务及逐题选择。需要重训所有预测函数时，另运行 `bash scripts/tte.sh refit`。同一软件和数值环境下要求压缩前内容一致，发现差异即停止。硬件或线性代数库可能引入末位差异。也可运行 `"$TTE_PYTHON" -m tgte.tte_restricted web` 和对应的 `alf`，仅构造计费过的输入，以另一种线性代数算法比对增量、只用结构的增量和直接预测成功率三项。绝对容差为 10⁻¹⁰，另记下标因数值平局变化的次数。

完成上面的环境安装后，也可以只运行 `bash scripts/tte-reproduce.sh`。该入口关闭 GPU，依次重做先导、全量拟合、独立计算、全部统计、逐题导出和两篇论文的表格核验。在解压包中，程序开始和结束时都按 `SHA256SUMS` 逐一核对文件。请在新解压的副本上运行，以免个人改动影响校验。

### 从原始轨迹复算

把代码包和轨迹包解压至同一父目录，两个包都有 `TTE/` 这一层。进入目录，安装上面的 CPU 依赖，执行 `bash scripts/tte-reproduce.sh --trajectories`。轨迹包中的文件列表为 `TRAJECTORIES.sha256`。此入口先核对 3,408 个批次的任务、改法、模型版本、种子、停止条件、动作解析、记录的最终状态和逐次得分，再从这八张成绩表开始拟合。可用 `TTE_WORKERS` 指定并行读取进程数。

轨迹也可以按环境下载。购物分包有 2,520 个批次，家务分包有 888 个批次，合起来与完整包的批次逐字节相同。只解压一个分包时，用 `bash scripts/tte-reproduce.sh --trajectories web` 或 `bash scripts/tte-reproduce.sh --trajectories alf` 指定从哪个环境的日志重算。另一环境从成绩表开始。两个分包都解压后可省略环境名。

拥有两环境的原始轨迹时，另运行 `"$TTE_PYTHON" -I scripts/tte_verify_sampling.py` 可独立核对 [sampling.json](sampling.json)。程序按每次作答及动作的输入重新计算 60 位种子，对两类种子分别查重，核对输入输出长度、设备分配及每阶段计数。输入上下文被截断与生成长度恰好达到上限分开统计。达到上限不代表指令一定没生成完。做完本地全量原生回放后增加 `--native`，另核对每个回放文件的轨迹摘要、作答数和动作数。该命令只检查记录，不会调用模型。

购物评分读取实际订单中的商品编号和选项。精简表对每道原题及其全部改法生成词表，只保留最高标价和标题、特性、描述中相关词的顺序。无关词之间连续的一段记作一个间隔，避免拼出原来不存在的短语。生成时对 13,631 个原题与已购商品组合，逐一核对每个字段对所有相关词组的匹配结果。可在具备原商品库与轨迹的副本里用 `"$TTE_PYTHON" -m tgte.tte_evidence` 重建并比对。训练和选择不读精简表。家务直接读取最后一个状态的 `won` 标志。

离线复算核对的是已记录的观察和结果。需要从初始状态重新执行每个动作时，准备好下面两个原生环境和数据，再运行 `bash scripts/tte.sh replay`。回放逐步比较全部观察。首轮和复测的原生回放计数分别记录在 `ENV-阶段-replay.json` 中。

同一目录下中断再启动时，程序先核对已有批次的原始轨迹摘要和 `runs/tte/audit/` 中的回放凭据，只重新执行尚未核对的批次。若更换模拟器版本或要从零开始复查，请把代码与轨迹解压到新目录。若只想先检查部分批次，可运行 `"$TTE_PYTHON" -m tgte.tte_audit web table --replay 10`，按每个模型的固定散列次序每十批取一批。抽样汇总写入 `runs/tte/audit/web-table-every-10.json`，不会覆盖全量汇总。

### 论文与图表

[中文源文](../../paper/tte.md)与[英文源文](../../paper/tte_acl/main.tex)共用同一批统计。表格核对可直接用 Python 3.11 标准库。排版另建环境，使用 fontconfig、Pango、HarfBuzz 和字体子集库，安装 DejaVu Sans、DejaVu Serif、Noto Sans CJK SC 和 Noto Serif CJK SC。英文编译还需要 TeX Live 的 pdfLaTeX、BibTeX、推荐字体和常用 LaTeX 扩展包。ACL 格式文件随[英文稿](../../paper/tte_acl/README.md)提供。

```bash
python3.11 -m venv .venv-tte-paper
.venv-tte-paper/bin/python -m pip install -r requirements/tte-paper.txt
python3.11 paper/tte_tables.py --check
python3.11 paper/tte_zh_tables.py
.venv-tte-paper/bin/python paper/tte_figures.py
.venv-tte-paper/bin/python paper/tte_render.py
.venv-tte-paper/bin/python paper/tte_word.py
.venv-tte-paper/bin/python paper/tte_build_acl.py --overleaf TTE-ACL-Overleaf.zip
```

英文脚本先打包，再从临时目录解压编译，检查引文、表格、页数与行号。中文脚本检查分页、可搜索文字、表格边界及文献链接。Word 稿由同一份中文源文生成。正文、14 张表和 6 个公式均可编辑。四幅图以高分辨率图片嵌入，矢量图和绘图程序放在 `paper/`。脚本按顺序对照原文，逐格核对表内数据，检查公式数量、图和文献链接。更换系统字体和排版库可能改变分页。若更新结果，`python3.11 paper/tte_tables.py` 和 `python3.11 paper/tte_zh_tables.py --refresh` 会分别重建英文和中文表格，正文解读需另外核对。

### 生成复算包

在带完整成果的仓库副本运行 `"$TTE_PYTHON" -m scripts.tte_pack TTE.zip`。同时拥有原始轨迹时，运行 `"$TTE_PYTHON" -m scripts.tte_pack TTE-trajectories.zip --trajectories`。单个环境的分包另取文件名，并在最后添加 `--environment web` 或 `--environment alf`。压缩包不包含模型权重、原生模拟器或完整商品库。

## 从模拟器重新采集

使用单独的工作副本保存新轨迹和新统计。已发布结果与原始轨迹摘要绑定，不能把新作答混入已锁定的表。主进程用 Python 3.11 和 [推理依赖](../../requirements/tte.txt)。模拟器分别运行在 `/venv/webshop`、`/venv/alfworld`，也可设 `ENV_PREFIX` 指向放置这两个子目录的路径。详见 [WebShop 环境](../../requirements/webshop.txt)、[ALFWorld 环境](../../requirements/alfworld.txt) 和 [解释器入口](../../scripts/env_python.sh)。

* WebShop 使用指定版本的[文本模拟器](https://github.com/princeton-nlp/WebShop/tree/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd)，源码放在 `data/webshop_src`，依赖放在模拟器环境或 `data/ws_packages`。执行 `.venv/bin/python -m scripts.download webshop` 和 `bash scripts/webshop_index.sh` 准备目录、只读商品表和全文索引。
* ALFWorld 使用 `$ALFWORLD_DATA/json_2.1.1` 下的 `train` 和 `valid_unseen`。默认根目录为 `~/.cache/alfworld`。使用 TextWorld PDDL，不需要图像渲染。
* 在线准备好权重缓存后再切换离线设置。执行 `HF_HOME=/workspace/.hf_home HF_HUB_OFFLINE=0 .venv/bin/python -m scripts.tte_models` 获取固定版本。可将 `HF_HOME` 统一换为其他本机目录。模型使用遵循相应授权。核对分片、分词器与版本用 `.venv/bin/python -m scripts.tte_manifest`。

新采集副本的 `results/tte/` 初始只需两份菜单、两份划分、两份筛选清单以及购物侧的 `web-instructions.json`、`web-review.json` 和 `web-ratings.json`。保留 `results/lete/split.json` 用于题号重合核验。不要执行会删除原工作副本数据的清理命令。完整重建菜单时，以下命令从指令和模拟器开始，已存在的菜单必须一致。

```bash
source scripts/runtime.sh
bash scripts/tte.sh menus
bash scripts/tte.sh all
.venv/bin/python -m tgte.tte_check
.venv/bin/python -m scripts.tte_dashboard
.venv/bin/python -m scripts.tte_cases
```

也可以按环境执行。例如先运行 `bash scripts/tte-four.sh web base`，再依次用 `.venv/bin/python -m tgte.tte_audit web base` 和 `.venv/bin/python -m tgte.tte_stats web --base` 检查原题。用 `bash scripts/tte-four.sh web table` 采集首轮改题后，`bash scripts/tte.sh freeze web` 生成预测和选择锁。锁定后才运行 `bash scripts/tte-four.sh web rebase retest`。随后 `bash scripts/tte.sh final web` 和 `bash scripts/tte.sh replay web` 汇总与逐步回放。家务用 `alf`。同一台机器支持四个设备共享队列、按完整批次恢复。原始轨迹与日志留在 `runs/tte/`。
