# LinkTask · WebShop 实验方法

按 [当时的 GOAL](../../docs/goal-linktask.md) §3 和 §4.2 实施。以 Qwen3-8B 冻结原版作筛选模型和先导解题者。保留之前 60 道原题的原版 8B 筛选轨迹，另从原题库中补测 78 道和首轮诊断中的 60 道。均使用 verify-v2 导航、8 次独立采样，按二值评分通过至少 5 次且公开短语搜索前五页内至少两种不同的合格标价。补测与后面的 Separate 使用不同的种子和运行目录。

将合格题按固定种子 20261229 打乱，从末尾依次取第一题和首个满足检查的搭档。组内两题的已知合格商品与筛选成功购买商品不得交叉。前 20 组用于先导，组内顺序固定。每组至少两种可行组合，筛选成功订单的笛卡尔积中至少一半超额。从首页回放最低价路径与一条替代路径，另测等额、差一分、缺件和错件。金额按分计算，中位数可含半分，总额向下取整。Split 按小数余数从大到小分配不足整分的尾差，并列按购买顺序。

所有版本共用多件购物提示和原生操作。每次购买后自动回到下一件的首页，已买商品和价格始终显示，不传递原生奖励。Separate 每题 12 步，Join、Link 每组共用 24 步。温度 0.9，关闭思考，每次最多输出 48 token。每版 8 次，Separate 用两道新测原题成功率的乘积。按组有放回重采样 10,000 次，固定种子 20261229，报告百分位区间。

## 先导判据

在查看先导成绩前明确以下分支。以 Join 减 Link 的组内差值为准。

1. 95% 区间下界大于 0 且至少 11 组 Link 有成功记录时进入主实验。
2. 若至少 10 组 Link 无成功记录，先将 λ 从 0.25 减半至 0.125。仍达不到多数有成功记录时，用接近零的正 λ（1/1,000,000）检查放宽极限。此时以分计的上限已是公式允许的最大值。如仍未通过则暂停主实验。
3. 若有成功记录的组占多数但降幅不明确，按计划试一次 λ=0.5，仍未达标即停止。调整时固定相同组和顺序，仅重测 Link，保留并报告所有尝试，不合并不同 λ 的成绩。

这是一项探索性筛选，不将多轮筛选后的区间当作独立确证。筛选模型的先导成绩不计入主实验。模型从未做对不等同于程序证明无解。

## WebShop 主实验

主实验固定 §4.3 指定的 λ=0.25。放宽到 0.125 用于判断是否进入主实验，两轮都公开。每组 Separate 分为两个独立会话，所以每个模型每组有 6 个题面、48 次作答。总计 11,520 个会话。Loose 总额为两个原题严格上限各减 1 美分后求和，因此所有单件都合格时一定通过。Loose 与 Link 只有金额数字不同。Split 各项上限之和与 Link 一致。所有模型使用相同购物说明和页面信息，保留各自的会话格式。Granite 使用官方分词器的聊天模板。三种 Qwen 使用相同的关闭思考模板。采样温度 0.9，top-p 为 1，不限制 top-k，按实验、模型、完整公开版本和重复号确定种子。上下文上限 32,768 token，必要时移除最早的完整轮次，当前页保留全部要求和已购清单。

主实验选用 Qwen3-4B、Qwen3-8B 加原有 WebShop LoRA、Qwen3-32B-AWQ、IBM Granite 3.3 8B Instruct。均冻结，第四个模型按非 Qwen、指令微调、可在 40 GB 单卡推理选择。模型版本见 `scripts/download.py`。按策略分配四张 A100，空闲卡分担剩余 32B 批次。每批存 40 条轨迹，32B 内部分为每题 8 条以控制显存占用。GPU 时按各批推理用时累加。不保证不同批次划分、GPU 和推理引擎下逐字相同。

主要比较依次用 Loose、Split 成功率减 Link 成功率。四个策略的均值在每组内计算，再按组重采样。区间表示题组间的不确定性，未覆盖训练种子或多重比较。全零校正仅处理四个评测策略都没有成功记录的 Link 组，保留全部组分母。额外列出不含先导的 40 组和去掉[标题疑点](inspection.md)的 35 组。

## 环境和命令

使用 README 中的 WebShop 全量索引、商品 SQLite、`.venv` 和 `/venv/webshop`。需要本机旧实验的 `runs/tgte/expanded/eval/8b` 和 `runs/8b/webshop/baseline/seed-20261228/adapter`。原题筛选之外的独立评测可直接读本目录内的冻结清单。模型下载在启用离线模式之前进行。

```bash
.venv/bin/python -m scripts.download 4b 8b selector granite
bash scripts/linktask.sh
```

每个 GPU 进程的批次以临时文件原子改名保存。再次执行时核对输入摘要并跳过已写入的批次。已完成先导时可单独继续主实验和回放。

```bash
source scripts/runtime.sh
bash scripts/link-models.sh main
.venv/bin/python -m tgte.link_stats main 4b 8b-lora 32b granite --audit 12
.venv/bin/python -m tgte.link_review
.venv/bin/python -m tgte.link_report
.venv/bin/python -m tgte.link_brief
.venv/bin/python -m pytest -q
```

原始轨迹保存在 `runs/linktask/`。先导的放宽轮用 `.venv/bin/python -m tgte.link_stats relaxed 8b --base pilot --audit 4` 复核。旧单处改题的分布用 `.venv/bin/python -m tgte.link_report --legacy` 复算，需要旧版 4B、8B 和 8B LoRA 原始轨迹。

## 消融设计与运行

按§4.4，保留主实验组和购买顺序，单独构造[不同预算与相对价格要求](budget/frozen.json)。λ=0.125 是先导放宽后的补充条件，λ=0.5 和 0.75 为预定消融。三个条件各通过 60 组。以合格商品价格中位数代替 8B 成功价格中位数后，42 组通过相同检查。改为第二件必须更便宜时有 17 组通过。后两项只与相同组的主实验成绩配对，不调换购买顺序或以不合格组补数。239 个条件各有两条独立回放路径。上述数字是任务构造结果，不能当作模型成绩。

件数实验保留原组的前两件，从其余人写购物目标中按固定顺序抽取商品名和限定词，公开原指令、短语和标题要求，过滤无明确上限、要求规格、重复目标商品和少于两种价格的题。初筛 516 道，388 道通过价格条件。同一 8B 选择器对每题采样 8 次，[256 道达到门槛](extension-screen.json)，[3,104 条轨迹回放一致](extension-replay.json)。按固定随机顺序为每组加第三件和第四件。每个件数条件内各原题只出现一次，跨件数有意复用前缀以支持配对。比较每个件数下 Loose、Link 成绩及两者的差距，3 件共 36 步、4 件共 48 步。

[三件](k3/frozen.json)与[四件](k4/frozen.json)版本各 60 组，共使用 180 和 240 道互不重复的原题。两条参考购买路径均在原生环境中通过，最长分别为 20 和 24 步。新增题由更严格的规则抽取商品名，件数变化也伴随商品内容变化，解读时需考虑这一限制。

以已冻结的题组直接运行三项消融可用 `bash scripts/link-ablations.sh frozen`。本机已由 Supervisor 托管一次性作业 `linktask_ablation`。使用 `supervisorctl status linktask_ablation` 查看状态，阶段日志在 `runs/linktask/ablations.log`，单卡日志在 `runs/linktask/{budget,k3,k4}/gpu*.log`。运行中无需重复启动。每个阶段写完全部批次后核对模型与主实验一致，再做配对统计、逐条回放和报告。

从筛选数据重新构造并复现消融的入口为 `bash scripts/link-ablations.sh budget` 和 `bash scripts/link-ablations.sh length`。两者在完整主实验轨迹可用后运行。
