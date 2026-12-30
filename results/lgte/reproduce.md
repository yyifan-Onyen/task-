# LGTE 复核指南

本轮先导的决策在 [protocol.md](protocol.md) 固定。两个模型的顺序始终为 4B、8B，模型名后缀 `-lora` 表示种子 20261228 的 WebShop 适配器。全流程在仓库根目录执行。以下命令使用本项目的 Python 3.11 环境。

## 直接复算统计量

`features-4b-lora.npz` 和 `features-8b-lora.npz` 包含全部 480 个标签及简单特征、来自 120 道原题的 627 个单条方向、每个方向对应的字段和每个改法的索引。单条版本的第二个索引为 −1。每行顺序对应 [labels.csv](labels.csv)。每个方向只属于一个原题。重算无需 GPU、商品库、模型或原始轨迹。依赖为 NumPy、SciPy 和 huggingface_hub（公共模块导入），建议以仓库锁定版本运行。命令将重建统计文件，核验时可在副本中执行。

```bash
source scripts/runtime.sh
.venv/bin/python -m tgte.lgte_cv --workers 8
.venv/bin/python -m pytest -q tests/test_lgte.py
```

[gate.json](gate.json) 含停止判定及二十次置换的分数。[oof.csv](oof.csv) 的每行对应一个模型和一个改法的五次平均折外预测。`null_7` 至 `null_26` 对应置换种子。置换对照取二十个 R² 的算术平均。[cv-parameters.json](cv-parameters.json) 依次列出每次重复、每个外折选中的方向权重和岭惩罚。标准化、超参选择和方向置换均隔离留出原题。

## 从冻结原题开始

需有项目中的原生 WebShop、SQLite 商品目录和索引、两套 Qwen3 快照、上面的两个 LoRA 适配器，以及四张可用显卡。候选池已存入 [screen.json](screen.json)，无需重新运行前期选题。若有原始 LinkTask 记录，可用 `python -m tgte.lgte_screen` 从两个旧池重建。重新采集请在独立副本中运行，保留原始结果。不同硬件或推理内核下，即使种子相同也可能出现生成差异。若新运行产生不同题单，程序拒绝覆盖原题单，应在该副本单独保存新结果。

```bash
source scripts/runtime.sh
bash scripts/lgte-four.sh screen
.venv/bin/python -m tgte.lgte_pool
.venv/bin/python -m tgte.lgte_audit boundaries
bash scripts/lgte-four.sh extract
bash scripts/lgte-four.sh pilot
.venv/bin/python -m tgte.lgte_audit screen
.venv/bin/python -m tgte.lgte_audit pilot
.venv/bin/python -m tgte.lgte_export
.venv/bin/python -m tgte.lgte_cv --workers 8
```

实际运行时，在连续前 168 道原题中已经确认 122 道符合要求，先冻结其中前 120 道，再让空出的显卡提取状态。全量筛查后重新生成清单，校验和一致。筛查均按重复编号对半分片。先导以三个原题共 96 次作答为一批，以文件锁分配给可用显卡。设备只影响批次的执行时间和分配，不改变批内顺序或解码种子。

[selection.json](selection.json) 保存原题结果和留出列表。[pilot.json](pilot.json) 只包含解题所需的原题及要求，见证路径单独保存在 [witnesses.json](witnesses.json)。[boundaries.json](boundaries.json) 统计每次只违反一条要求的合成反例。两份 replay 文件存储逐批轨迹哈希及回放计数。原始轨迹在 `runs/lgte`，包含生成内容、每步观察、随机种子、原生分数和耗时。复核动作时应在全新目录解压原始轨迹，避免沿用已有的回放缓存。

[episodes.csv](episodes.csv) 包含两阶段每次作答。原题编号为 variant 0，新题编号 1、2 表示单条，3、4 表示双条。每个改法的成功率是八次二值结果的平均。失败分类以商品编号为准，另报规格也完全相同的旧订单次数。成本按单卡各批次从开始交互到评分结束的实耗秒数相加，提取含分词与前向。统计不计加载、闲置、CPU 验证、统计拟合与已有 LoRA 的训练时间。输入 token 按每个完整提示累计，缓存复用不作扣减。

## 论文排版

安装 Noto Serif CJK SC、Noto Sans CJK SC 与 DejaVu 字体。报告环境使用 Markdown 3.11.5 和 WeasyPrint 70.0。

```bash
.venv-report/bin/python paper/figures.py
.venv-report/bin/python paper/render.py
```
