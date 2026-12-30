# LETE 复算说明

## 从公开成绩复算

在仓库根目录执行下列命令。Python 3.11 依赖版本见 [lete.txt](../../requirements/lete.txt)。复算成绩无需加载模型、模拟器或原始轨迹。

```bash
source scripts/runtime.sh
.venv/bin/python -m pytest -q
.venv/bin/python -m tgte.lete_audit
.venv/bin/python -m tgte.lete_results all
.venv/bin/python -m tgte.lete_review sensitivity
.venv/bin/python -m tgte.lete_budget
```

- [事先约定](protocol.md)和 [38 次训练清单](manifest.json)给出选择规则与实验单位。web、alf、solver 分别指购物编辑器、家务编辑器、购物做题模型。lete 和 blind 分别表示可见分数和隐藏分数，末尾 0、1、2 对应三个训练种子。
- verified.json.gz 与 alf-verified.json.gz 按原题编号保存候选列表和回放动作。所有 j 都从零开始指向 choices 的第 j 项，空值表示原题。其内部的 ids 指向单条要求。web-table.json 和 alf-table.json 的 wins 按候选列表的顺序存储八次答对数。
- evaluation 下每个环境的 locked.json 保存最终选择。每个模型的 history 文件按轮记录已试过的编号和成绩，scores-1 至 scores-3 为试做，scores-0 只含独立复测。results.json 按方法列出逐题答对数。不同方法选到同一改法时，同阶段的八次测量共用。
- training 下逐次保存配置、曲线和最终适配器摘要。value 下是新做题模型各自对 60 道原题和 60 道改题的复测。汇总的 error 越小越好，差值按名称中的前者减后者。区间按原题配对重采样。double-zero 文件只列两个模型都实际测过且全错的相同改题。

## 从本机环境重跑

需要原始 WebShop、ALFWorld、已固定的 Qwen3 快照、此前两种环境的四个做题 LoRA 和 runs/lgte/screen 原题轨迹。这些大文件不在 Git 中。WebShop 和 ALFWorld 使用各自的 Python 环境。完整重跑应使用独立工作区保留原结果，将本轮 results/lete 的输出和 runs/lete 移出新工作区，保留 manifest.json、protocol.md 及说明。断点续跑则直接沿用原目录。

```bash
source scripts/runtime.sh
.venv/bin/python -m tgte.lete_pool --workers 10
scripts/env_python.sh alfworld -m tgte.lete_house --limit 450 --workers 10
bash scripts/lete-four.sh table
bash scripts/lete-complete-table.sh
.venv/bin/python -m scripts.lete_run all
.venv/bin/python -m tgte.lete_audit --local
.venv/bin/python -m tgte.lete_results all
.venv/bin/python -m tgte.lete_review sensitivity
.venv/bin/python -m tgte.lete_budget
```

四张卡各运行独立进程。训练由本仓库的单卡驱动调用 verl 0.8.0 的 GRPO 组优势、策略损失和优化器。做题训练的在线采样用本仓库原有 Qwen3 推理内核，评测用 vLLM。每次采样后做一轮更新，策略裁剪前的旧概率取更新前的同一模型。适配器存放在 runs/lete/models 下。每轮生成由种子控制，不保证跨 GPU 调度或软件版本逐位相同。

## 论文与审计

[论文](../../paper/LETE.pdf)与[结论](../../docs/experiment/2026-12-30-lete-summary.md)的主表可由 web-results.json、alf-results.json 和 value-results.json 直接查阅。budget.json 记录实际运行和按方法计算的成本。audit.json 汇总完整性检查。重载后编号的差异见[逐卡核验](../../docs/experiment/2026-12-30-lete-recheck.md)。抽样审查由 AI 完成，见 web-review.json、alf-review.json，独立人工复核尚缺。

在有 Noto CJK 字体、Markdown 和 WeasyPrint 的报告环境中，用以下命令重建图表及 PDF。

```bash
.venv-report/bin/python paper/lete_figures.py
.venv-report/bin/python paper/lete_render.py
```
