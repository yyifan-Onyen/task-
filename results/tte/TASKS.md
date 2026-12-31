# TTE 任务包 · Tasks without outcomes

这份包只含任务和已冻结的选题记录。可以先分发给做题者，评分文件和参考路径另存。以下命令在解压后的 `TTE/` 目录运行。

```bash
sha256sum --quiet -c TASKS.sha256
```

## 直接取出任务

`tasks/web/` 对应购物，`tasks/alf/` 对应家务。两个目录的文件结构相同。每条 JSON 记录占一行，编码为 UTF-8。

| 文件 | 选择方式 |
|---|---|
| `structural-32.jsonl` | 按原设计的结构版选题。共享函数和方向只读题目和改法特征，用 32 个题对校准 |
| `tte-32.jsonl` | 论文的主比较版本。共享函数和方向还使用原题首轮成功率，用 32 个题对校准 |
| `probe_shared-32.jsonl` | 共享模型排序，把与 32 对校准相同的作答开销用于试做候选 |
| `menu.jsonl` | 该环境的全部合法改法，每个改法一行 |
| `assignments.csv` | 21 种方法、5 档预算、2 种留出和 6 个模型的全部选择。用 `parent` 和 `j` 查同目录菜单 |

每种单独导出的策略有购物 2,400 行、家务 1,200 行。不同模型、留出方式和策略可能选中同一任务。这里的行数指选题记录数。菜单共 300 道原题和 5,000 个改法。选择表共 378,000 行。

下面的 Python 例子提取整族留出时，按原设计给 Qwen3 4B 选出的 200 道购物题。模型读 `instruction`。模拟器重置时取 `task` 和 `edit`，并为新作答另设种子。购物限 12 步，家务限 30 步。新作答需要另外准备各自的环境数据。

```python
import json
from pathlib import Path

directory = Path("tasks/web")
with (directory / "structural-32.jsonl").open(encoding="utf-8") as f:
    rows = [r for r in map(json.loads, f) if r["holdout"] == "family" and r["model"] == "q4"]
assert len(rows) == len({r["parent"] for r in rows}) == 200
print(rows[0]["instruction"])
```

`holdout` 取 `agent` 表示逐个留出，`family` 表示同时留出同族两个模型。`k` 标记对应的校准题对预算。试做策略以相同的目标作答次数为上限。`fold` 和 `j` 从零开始，`parent` 按字符串读取。模型代号见下表。

| 代号 / ID | 目标模型 / Target model |
|---|---|
| q4 / q8 | Qwen3 4B / 8B |
| l3 / l8 | Llama 3.2 3B / 3.1 8B |
| g4 / g12 | Gemma 3 4B / 12B |

## Use a different budget or strategy

The package contains the instructions, reset arguments and frozen assignments. It excludes forecasts, response scores, model outputs and solution paths. Run the examples from the extracted `TTE/` directory. Only give the solver the instruction and the usual environment observations. You will need the simulator and its data to execute the tasks. Use a fresh episode seed.

Use `tasks/web` for shopping or `tasks/alf` for household tasks. The three ready-to-use files give selections under the budget for 32 pairs. The structural model follows the original formula. The main TTE model adds the original score as a feature. The shared ranking strategy spends the corresponding calibration budget on trying edits. Each strategy contributes 3,600 assignments across two holdouts. Multiple assignments can select the same task.

The example below retrieves 100 household tasks selected for Gemma 3 12B with its whole family held out and a budget of eight calibration pairs. Use `agent` for a single held-out agent or `family` to hold out both sizes. Valid settings of `k` are 0, 8, 16, 32 and 64. Keep parent IDs as strings. Fold and edit indices are zero-based.

```python
import csv
import json
from pathlib import Path

directory = Path("tasks/alf")
with (directory / "menu.jsonl").open(encoding="utf-8") as f:
    goals = {(r["parent"], r["j"]): r for r in map(json.loads, f)}
with (directory / "assignments.csv").open(newline="", encoding="utf-8") as f:
    picked = [
        goals[r["parent"], int(r["j"])]
        for r in csv.DictReader(f)
        if (r["holdout"], r["model"], r["method"], r["k"]) == ("family", "g12", "structural", "8")
    ]
assert len(picked) == len({r["parent"] for r in picked}) == 100
print(picked[0]["instruction"])
```

The menus contain 4,000 shopping and 1,000 household edits. Their assignment tables cover 252,000 and 126,000 decisions respectively. They include five budget levels, 21 methods and six agents. The scores for these tasks are distributed separately with the analysis. Keep that archive separate for blind use.
