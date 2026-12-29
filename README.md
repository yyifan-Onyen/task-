# 从成败轨迹选择练习起点

本项目按 [GOAL.md](GOAL.md) 实现多轮智能体的在线 GRPO 后训练。核心问题是，从模型自己走过的中间状态开始练习，能否让它在未见任务上更常从头成功。

实验使用 Qwen3-4B 和 Qwen3-8B，分别在 ALFWorld、ScienceWorld 和 WebShop 上独立训练。每个组合都运行普通 GRPO、自主选点 GRPO、高阶选点 GRPO，各使用三个配对的训练种子。完整的设计、预算、候选排序、统计口径与适用范围见 [实验协议](docs/protocol.md)。

## 当前实验进度

主实验正在四张 A100 40 GB 上运行。本次提交包括可运行的训练与评测代码、锁定的协议、依赖、任务划分、训练前的选点结果和复查记录。完整测试表与报告将在所有方案和种子完成后提交。

- 两个规模各对 864 道训练题从头尝试四次，共 6,912 条初始轨迹。详见[初始采样数据](results/initial.csv)。
- 两种方法分别有 2,980 个候选名额。自主组采用 308 个中途起点，参考组采用 311 个。每个采用位置均已重新回放，前缀观察与环境进度全部匹配。完整成功路线的独立复查未出现成功转失败。
- 查看[候选汇总](results/selection.csv)、[逐题决定](results/task_starts.csv)、[真实任务示例](results/examples.json)、[环境复查](results/simulator_checks.json)与[补充分析计划](docs/mechanism.md)。准备阶段的数据只说明选点和可恢复性，未见题的成功率由后续测试给出。

## 运行

在项目根目录执行以下命令。本机已配置项目虚拟环境和三个原生模拟器。检查命令不下载数据、不修改权重。

```bash
bash scripts/setup.sh check
source scripts/runtime.sh
.venv/bin/python -m scripts.status
```

四个进程各用一张卡，独立实验并行推进，单个策略不跨卡同步。在准备好的新工作副本中执行以下命令，可运行主实验、补充测试、解码检查、原生回放、审计和数据导出。

```bash
bash scripts/run_study.sh
```

如需附加训练对照，设置 `CONTROL_SEEDS=3`，并用 `CONTROL_EXTENDED=1` 纳入完整 ScienceWorld 评测。若还要让相同权重在全新进程中重新做题，设置 `REPEAT_SCOPE=science`、`main` 或 `full`。一次完整调用可以写成 `CONTROL_SEEDS=3 CONTROL_EXTENDED=1 REPEAT_SCOPE=full bash scripts/run_study.sh`。补充项目均单独计费，不合并两轮测试结果。

以下命令分步运行主实验。

```bash
source scripts/runtime.sh
.venv/bin/python -m scripts.matrix --gpus 0 1 2 3
.venv/bin/python -m scripts.audit
.venv/bin/python -m scripts.analyze --workers 4
```

- 使用 `--dry-run --commands` 查看每条命令。使用 `--stages initial nominate self reference` 仅准备起点，或使用 `--stages train test extended` 接续训练与评测。
- `runs/logs/study.log` 和 `runs/logs/jobs/workflow.jsonl` 记录本次执行，独立作业日志存放于 `runs/logs/jobs/`。状态命令只读取进度，不显示测试成绩。
- `.venv/bin/python -m scripts.observe --wait 600` 可在前台等待当前作业切换或发现日志长时间不更新，最长 600 秒。加上 `--pid <调度器进程号>` 可同时检测调度器退出。
- 相同命令可继续未完成的任务。脚本识别原子写入的完成标记。训练每六个生成批和结束时保存适配器、优化器、题目队列、每题进度和预算。恢复只读本地生成的检查点。中断后会从最近一次检查点重做尚未提交的批次。
- 若更换模型、任务划分、种子或预算，使用新的运行目录或新的工作副本，保留原实验。不要将其他实验的已有文件混入当前目录。
- 校验命令 `.venv/bin/python -m scripts.audit --available` 可以在运行途中使用。只有完整复查通过才会写出 `runs/checks/audit.json`。分析程序要求全部 54 次训练和 80 次分区评测通过校验。

## 环境和数据

本机使用 Linux、4 张 NVIDIA A100 40 GB、Python 3.11、PyTorch 2.11.0+cu130、FlashAttention 2.8.3、Transformers 5.5.4、PEFT 0.22.0 与 [TRL 1.4.0](https://huggingface.co/docs/trl/grpo_trainer)。TRL 负责分组优势、GRPO 损失、反向传播与优化器。外层采样循环在原生环境中逐轮决策，按实际生成量精确停下。vLLM 0.22.1 只在独立进程中处理参考组提名，训练明确设置 `use_vllm=False`。本机共享环境可能出现 TRL 的 vLLM 版本提示。新建环境时将二者单独安装，避免它们的可选依赖要求不同的 NumPy 版本。

在另一台 CUDA 机器上，安装 uv、Conda、C/C++ 编译工具、CMake、匹配的 CUDA 工具链、curl 和 unzip，然后执行下列命令。首次下载和建索引需要联网，正式训练及评测都在本地进行。WebShop 建库需要较多主机内存。空间不足时可先将模型缓存指向容量更大的磁盘。

```bash
export HF_HOME="$PWD/.cache/huggingface"
bash scripts/setup.sh all
```

Linux x86-64 的 Conda 发行包 SHA-256 和解析后的 Python 依赖在 [requirements/linux-64](requirements/linux-64)。[实机记录](results/environment.json)保存本次使用的硬件及包版本。三个模拟器用隔离安装再次验证了小组重置与动作复现。新装参考选点环境单独解析 vLLM 的 NumPy、OpenCV 与 CUTLASS 依赖。实机共享环境沿用已有的可用组合，实际完成的提名和训练日志分别保存。

检查命令还会对照 [386 个 PDDL 问题、ScienceWorld 的 JAR 和有序购物目标的校验值](configs/native_inputs.json)。任务清单、预算和运行时代码各有单独的 SHA-256 文件。环境与模型校验可按如下方式运行。

```bash
source scripts/runtime.sh
.venv/bin/python -m scripts.environment
.venv/bin/python -m scripts.preflight --hash
```

若有可用的训练基础解释器，可将 `TRAIN_BASE` 指向该 Python 的完整路径。本机复用 `/venv/sarl/bin/python`，仅在项目的 `.venv` 增添本项目所需包。模拟器默认复用 `/venv/{alfworld,sciworld,webshop}`，新机可在 `.native/` 创建，或通过 `ENV_PREFIX` 指定根目录。三个进程环境分别使用 Python 3.9、3.8 和 3.8，后两者使用 OpenJDK 11。依赖清单在 [requirements](requirements/)。若机器已准备好运行环境，只需执行 `bash scripts/setup.sh data`。

| 资源 | 运行方式与出处 |
|---|---|
| 策略模型 | [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) 和 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) 使用相互独立的权重、初始轨迹和训练输出 |
| 参考提名 | [Qwen3-32B-AWQ](https://huggingface.co/Qwen/Qwen3-32B-AWQ/tree/0499c3ac83fdef8810b907a23894ba91e95eddd8) 只能输出同一批原轨迹中的位置标签 |
| ALFWorld | [TextWorld PDDL 数据](https://github.com/alfworld/alfworld/releases/tag/0.2.2)，保留原始状态转移与成功判定，缓存编译结果和按具体容器区分的固定命令名称 |
| ScienceWorld | [ScienceWorld](https://github.com/allenai/ScienceWorld) 1.2.3，按官方变体编号划分，保留原生负分、部分分和完成条件，关闭简化 |
| WebShop | 使用[固定版本的官方文本模拟器](https://github.com/princeton-nlp/WebShop/tree/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd)，参照[官方安装流程](https://raw.githubusercontent.com/princeton-nlp/WebShop/master/setup.sh)建索引。商品与人写指令来自[固定版本的公开数据镜像](https://huggingface.co/datasets/HongbangYuan/webshop/tree/0129d4a81dbdb827e76afd20a1e2c38b61098613)。本地加载 1,181,430 件商品和 12,087 条人写指令，Lucene 索引包含 1,181,370 条非空记录 |

模型、数据和代码来源分别记录在 [模型文件校验值](configs/model_hashes.json)、[商品数据校验值](configs/webshop_data.sha256) 和 [模拟器代码校验值](configs/webshop_source.sha256)。基础权重、商品库与回放缓存均未放入项目压缩包。

## 方法实现

| 文件 | 责任 |
|---|---|
| [任务划分](tgte/splits.py) | 先确定训练、开发、测试实例并检查重叠。计算配置及清单文件哈希，防止训练过程中换题 |
| [原生环境](tgte/native.py) | 保留重置、动作、观察、环境进度和原生奖励，模拟器进程通过有序 JSON 消息与策略进程交互 |
| [选点](tgte/selection.py) 和 [参考组](tgte/reference.py) | 分析共同前缀和成败分叉，失败源须有成功续做。参考组只能提名位置，候选数逐题匹配 |
| [回放及对话编码](tgte/rollout.py) | 每次还原都核对所有已发生的状态。回放计入原操作上限。模型可见的上下文只包含固定规则、当前指令、过去的动作与观察 |
| [课程](tgte/curriculum.py) | 连续两组全胜后减半起点深度。提前后连续两组全败且等分则退回。末段强制从头做原题 |
| [生成器](tgte/policy.py) | 生成与训练共享同一份 Qwen3 参数和当前 LoRA。分块 KV 缓存只存当前交互的历史，不使用未来信息 |
| [TRL 训练器](tgte/trainer.py) 和 [预算循环](tgte/train.py) | 将原始生成 token 交给 GRPOTrainer，观测与回放不参与损失。只计算有损失位置的输出投影，跳过零优势项时仍按全批归一化 |
| [完整审计](tgte/audit.py) | 重新计算候选、提名提示摘要、试做选择、分组、优势、掩码、提前与回退、实际预算和评测权重对应关系 |
| [统计](tgte/statistics.py) 和 [度量](tgte/metrics.py) | 按题配对，计算分层区间、每种子胜负、回放成本、训练信号与关键决定的练习机会 |

单次训练和评测示例如下。正式比较使用 [固定计划](configs/study.json) 中的每项设置，下例对应其中一条原始起点基线。若该作业已在矩阵内运行，不要同时向同一目录写入。

```bash
source scripts/runtime.sh
export CUDA_VISIBLE_DEVICES=0
.venv/bin/python -m tgte.train alfworld 4b baseline --seed 20261228 \
  --budget 786432 --batch 32 --pages 300 --lr 0.000015 \
  --last-fraction 0.20 --micro-tokens 8192 --save-every 6
.venv/bin/python -m scripts.sample alfworld 4b test --batch 40 \
  --adapter runs/4b/alfworld/baseline/seed-20261228/adapter
```

## 结果目录

每个 `runs/<4b或8b>/<环境>/` 下的 `train/` 存储训练前从头采样，`nominations/` 存储高阶模型标签和调用量。两个选点组的 `probes/` 包含每个候选的试做证据，`starts.json.gz` 只包含接手前信息。主基线无需读取这些起点。

训练结果位于 `runs/<规模>/<环境>/<方案>/seed-<种子>/`。

- `adapter/adapter_model.safetensors` 和 `adapter/adapter_config.json` 是完整的 PEFT 适配器，须与同版本基础模型一起加载。
- `complete.json` 含实际生成量、更新次数、课程事件、参数摘要和耗时。
- `episodes/` 保存每批完整交互，`steps/` 是去除长观察后的训练日志。
- `test/` 是主测试集，`extended/` 是 ScienceWorld 补充测试集。二者均从第一步出发。原始模型的同名评测目录直接位于环境目录。
- `results/` 中的表格由原始轨迹复算。成功率与差值为 0 至 1 尺度的数值或相应的有符号差值，报告中差值转为百分点。

## 独立检查

```bash
source scripts/runtime.sh
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q
.venv/bin/ruff check tgte scripts tests
.venv/bin/python -m scripts.check_science_resets
.venv/bin/python -m scripts.check_science_resets --extended
scripts/env_python.sh alfworld -m scripts.verify_alf_cache
scripts/env_python.sh alfworld -m scripts.replay_check alfworld --workers 8
scripts/env_python.sh webshop -m scripts.replay_check webshop --workers 2
scripts/env_python.sh sciworld -m scripts.replay_check sciworld --workers 4
```

这些回放脚本检查训练前的原始交互。ScienceWorld 的编号消歧菜单和部分动态观察可能随重置改变，按首次出现差异的位置记录。检查不会把不同状态强行当作相同起点。GPU 解码一致性检查使用 `bash scripts/check_policy.sh`，需在四张卡都空闲时运行。测试中的小型随机初始化模型只验证软件行为，不参与正式结果。

### WebShop 的一次缓存修复

在 4B 普通组、种子 20261228 的第 18 号采样批，另外 31 行已结束，但仍持有解码缓存页。最后一行无法继续分配缓存，第一次尝试及自动重试都在提交该批之前退出。上一个完整检查点已完成编号 0 到 17 的批，共 27,239 个生成 token 和 17 次更新。

修复只在原本抛出异常的路径生效。保留最后一个原生环境、采样随机数生成器与剩余预算，用已发生的完整历史重新填充缓存。若单独重建后仍不足则继续报错。已有权重、组大小、缓存页配置、任务顺序与生成上限均未调整。[修复前的校验清单](configs/runtime.v1.sha256)、[逐行差异](configs/last_slot.patch)及[修复后的清单](configs/runtime.sha256)同时保留。失败进程的占卡时间计入执行表。训练预算统计最终提交到运行记录的生成量，未提交批的重试不作为新的训练样本。

恢复是在另一张卡上进行的。第 18 号批实际消耗 1,562 个生成 token，使用 275 页，未触发新分支。中断前尚未提交的两次部分采样没有保留，无法逐条比对。另存了这一批开始前的 LoRA 用于复查。解压项目与轨迹包、准备好 4B 基座和 WebShop 后，执行 `source scripts/runtime.sh` 和 `CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.check_cache_recovery --results runs/checks/local-recovery`。它用同一个种子在原缓存与更大的缓存上分别重新采样，逐行比较动作 token、观察和奖励。另在 173 页的小缓存上固定第 17 号批的真实命令，确保进入重建分支。两种检查均不更新权重。四卡版本为 `bash scripts/check_cache_recovery.sh`。

## 复查某一次决定

将 `TGTE-trajectories.zip` 与项目包解压在同一根目录。以下命令使用 Python 标准库，读取已有记录。默认示例依次为加热土豆、煮沸物质和购买指定尺码的鞋。

```bash
python3 -m scripts.trace alfworld initial --member 2
python3 -m scripts.trace alfworld probe --member 1 --observations
python3 -m scripts.trace sciworld probe
python3 -m scripts.trace webshop train --seed 20261228
python3 -m scripts.trace sciworld train --model 8b --task mendelian-genetics-known-plant/6 --iteration 26
python3 -m scripts.trace webshop test --model 4b --arm baseline --task 0 --member 1
```

`--member` 从 1 开始，对应同组中的一条轨迹。训练批编号 `--iteration` 从 0 开始。每行标明动作来自回放还是当次生成。`--json` 返回所选记录的原始 token ID、观察、环境进度和回报。查看测试时需提供准确的 `--task` 编号。工具只读日志，训练过程不调用它。

## 使用适配器

每个规模的每种方案单独打包。解压所需的 `TGTE-4B-self.zip` 等文件到项目目录，保持 `runs/` 目录结构。主实验的索引 `results/adapter_index.csv` 记录每个目录对应的基础模型修订、参数数目、配置和权重哈希。只推迟题目的索引另存于 `results/deferral/`。

在本机项目环境下可用以下命令加载 4B 自主组第一种子的 ALFWorld 策略。

```bash
source scripts/runtime.sh
CUDA_VISIBLE_DEVICES=0 .venv/bin/python - <<'PY'
from pathlib import Path
from tgte.policy import load_policy
from tgte.identity import saved_adapter, state_digest
from peft import get_peft_model_state_dict

adapter = Path("runs/4b/alfworld/self/seed-20261228/adapter")
model, tokenizer = load_policy("4b", adapter=adapter)
model.eval()
assert state_digest(get_peft_model_state_dict(model)) == saved_adapter(adapter)
print(model.config.model_type, tokenizer.eos_token_id)
PY
```

适配器配置保留训练时基础模型的本地路径。换机器时先按索引下载相同修订的 Qwen3，再通过 `PeftModel.from_pretrained(base_model, adapter_directory)` 显式传入基座。项目的 `load_policy` 已按这个顺序加载。各环境独立训练，请勿把三个环境的适配器叠加在一起。

要让策略独立重做一小批任务，可指定单独的输出目录。它不覆盖正式评测。

```bash
source scripts/runtime.sh
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.sample alfworld 4b test \
  --batch 40 --take 4 --out runs/local-check/alf-4b \
  --adapter runs/4b/alfworld/self/seed-20261228/adapter
```

单独重测与主表的批量形状可能不同。BF16 计算次序、ScienceWorld 的编号菜单和动态观察都可能影响后续交互。逐个 token 与 Transformers 的核验可在四张卡空闲时运行 `bash scripts/check_logits.sh`。解码核验固定输入历史，正式评测每一步由当前策略生成。

## 重新生成文档和归档

报告依赖 Python 3.11、Chromium、Noto CJK 字体和 LibreOffice Impress 的 `soffice`。Linux 上使用 `dpkg-deb` 将字体解到项目数据目录，安装浏览器需要本机有相应的系统库。普通阅读 PDF 或离线 HTML 无需安装这些工具。

```bash
bash scripts/setup_report.sh
bash scripts/reports.sh
.venv-report/bin/python -m scripts.archive --out exports
```

报告从已审计的表格生成，案例与文字解释针对这次记录。新训练若改变了具体案例或准备阶段的数量，须同步复查案例说明。生成脚本检查打印分页、字体宽度、主表数字、离线交互和移动端布局。打包脚本逐一校验文件哈希和压缩包内容。归档时需有完整的原始轨迹及适配器。每个包自带内部校验清单，外部可在同一目录使用 `sha256sum --check TGTE-SHA256.txt` 核对全部交付文件。
