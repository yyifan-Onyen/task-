# Replicating the TTE study

[Article in ACL format](../../paper/TTE-ACL.pdf) · [LaTeX source](../../paper/tte_acl/main.tex) · [Chinese article](../../paper/TTE.pdf) · [Editable Chinese manuscript](../../paper/TTE.docx) · [中文复现指南](README.md) · [Results browser](index.html) · [Task browser](cases.html)

The study asks whether records of task edits transfer across agents and how to spend a new agent’s interactions. It uses six fixed chat models, two text simulators, 300 original tasks, and 5,000 edits. The release includes the full menus, response masks, predictions, decisions, costs and evaluation statistics. The optional trajectories archive contains the episode logs. No model checkpoints are distributed.

The [replication record](replication.json) gives the checksums of the papers and task and trajectory archives. It also reports five ways to rebuild the analysis, a second full native replay from a fresh extraction and checks of the exported assignments. No new model episodes were added for these checks.

## Quick check with standard Python

Start in the top-level `TTE/` directory of the extracted archive or in the repository root. Use Linux and Python 3.11. The SHA-256 manifest is included in the archive.

```bash
sha256sum --quiet -c SHA256SUMS
python3.11 -IS scripts/tte_verify.py
```

The [standalone checker](../../scripts/tte_verify.py) imports only the standard library. It reconstructs the source lists, calibration prefixes, tie orders, trial allocations and costs. Given the locked forecasts and round-one scores, it reproduces all 378,000 selection decisions before consulting retest outcomes. It then verifies 16,520 point estimates, both paired differences for each estimate and the costs in the exported CSV files. The full statistical check below also verifies the intervals.

## Refit and evaluate on CPU

```bash
python3.11 -m venv .venv-tte
.venv-tte/bin/python -m pip install -r requirements/tte-offline.txt pytest
source scripts/runtime.sh
.venv-tte/bin/python -m pytest -q tests/test_tte.py
bash scripts/tte-reproduce.sh
```

Use a fresh extraction. The script runs the archived pilot, training, calibration, selection, the 20 alternative calibration orders, independent numerical checks, estimates and bootstrap intervals, curve generation, the task export and both sets of manuscript tables. It regenerates the interactive results, then checks the archive manifest again. The exact file checks assume the recorded numeric environment. Other library builds or hardware may change floating-point rounding.

To run individual steps, use `source scripts/runtime.sh` and set `export TTE_PYTHON=.venv-tte/bin/python`. Then run `bash scripts/tte.sh refit` to fit from round one or `bash scripts/tte.sh report` to analyze the frozen predictions. The [restricted refit](../../tgte/tte_restricted.py) only supplies the charged rows for its three estimators. It uses singular value decomposition and augmented least squares, checking 900,000 predictions and 54,000 choices. Run `"$TTE_PYTHON" -m tgte.tte_check` for the separate [summary check](../../tgte/tte_check.py), which computes parent-level differences before resampling.

For a separate RQ1 check, run `.venv-tte/bin/python -I scripts/tte_verify_transfer.py`. This [NumPy-only verifier](../../scripts/tte_verify_transfer.py) derives tied ranks from pairwise signs and covariance from all pairwise edit differences. It checks all 15 agent pairs, split halves, repeated measurements, pooled scores, undefined cases and the within-task decomposition. The checks cover 1,594 shopping and 1,356 household estimates with their intervals. Many of these estimates use the same observations.

### Sharing instructions without outcomes

Run `.venv-tte/bin/python -m scripts.tte_pack TTE-tasks.zip --tasks` to build the [score-free task archive](TASKS.md). It contains all 5,000 edits, the 378,000 assignments and ready-to-use instructions for the original structural specification, the main TTE model and shared ranking with trials at the 32-pair budget. The exporter only reads the menus, splits and sealed prediction and decision files. The archive excludes forecasts, scores and reference paths. Extract it separately for blind use.

### Starting with the optional raw logs

Extract both archives to the same parent directory, so the two `TTE/` directories merge. From that directory, use the CPU environment above and run `bash scripts/tte-reproduce.sh --trajectories` in place of the last command. This verifies 3,408 compressed batches, checks the action strings, seeds, instructions, terminal flags and scores, and reconstructs the eight panels before refitting.

The two smaller archives provide the same batches split by environment. You can merge both with the code archive and run the same command. If you only have one environment’s logs, append `web` or `alf` to the command. That run rescores the available logs and uses the released panels for the other environment.

With both sets of logs available, `.venv-tte/bin/python -I scripts/tte_verify_sampling.py` independently derives the episode and action seeds, checks uniqueness within each set and verifies the device and token counts in [sampling.json](sampling.json). Input truncation and reaching the output length limit are separate observations. After a full local native replay, add `--native` to compare each batch digest, episode count and action count with its replay receipt. This check reads the existing logs and requires no model weights.

For a shopping order, `web-evidence.json.gz` provides the displayed upper price in cents and the order of task-relevant words in the title, features and description. Gaps preserve phrase boundaries. The [builder](../../tgte/tte_evidence.py) checks every task phrase on every field against the full catalog for all 13,631 observed task–product pairs. The offline scorer uses the recorded product and options. For household tasks it reads the simulator’s final `won` flag.

To execute logged actions afresh in native simulators, follow the simulator installation section of the [full guide](README.md) and run `bash scripts/tte.sh replay` with the raw archive and simulator resources available. This separate operation compares the observations after every action. It needs no model weights. [Audit totals](audit.json) include 5,909,740 logged actions. Shopping uses the specified binary checks on the modified instructions. Household tasks use modified PDDL goals. These scores are specific to those settings.

A rerun in the same directory checks the original log bytes against the recorded digests and skips native execution for batches already verified under `runs/tte/audit/`. Extract to a new directory for a fresh run or to check a different simulator build. To test a sample first, use `"$TTE_PYTHON" -m tgte.tte_audit web table --replay 10`. It checks every tenth batch in a fixed order per model and writes the sample report under `runs/tte/audit/`. Only a full run writes the released replay totals.

## Trace a result

Open [the task browser](cases.html) locally and choose English. It covers all 300 originals and 5,000 edits at the 32-pair budget cap. It opens the eye cream example in shopping and the apple example in household tasks. Select an edit to inspect all six agents, the per-round counts and the complete instruction. The trial labels identify exactly which round-one scores the chosen comparison strategy used. The browser works offline.

For environment `web` or `alf`, the following Python expression retrieves the main estimate and the paired contrast with trying edits ranked by the shared predictor.

```python
import json
from pathlib import Path

for env in ("web", "alf"):
    root = Path("results/tte")
    data = json.loads((root / f"{env}-results.json").read_text())
    rows = data["family"]["budgets"]["32"]["macro"]
    print(env, rows["tte"]["deviation"])
    print("TTE minus shared + trials", rows["probe_shared"]["tte_minus"]["deviation"])
    print(rows["probe_shared"]["cost_per_fold"])
```

The family-holdout estimates for TTE and shared ranking followed by trials are 0.4017 and 0.3808 in shopping, and 0.4471 and 0.4327 in household tasks. A positive TTE-minus-control difference favors the control for deviation. The gap uses unrounded values.

| File suffix | Contents |
|---|---|
| `-menus.json.gz`, `-split.json` | All variants, executable witnesses and five groups of parent identifiers |
| `-base.json`, `-table.json` | Round-one scores on originals and edits. The lowest bit of a mask is the first outcome |
| `-predictions.json.gz`, `-lock.json`, `-stress-lock.json.gz` | Sealed forecasts and choices, checksums and alternative calibration sequences |
| `-rebase.json`, `-retest.json` | New seeds on originals and edits. The retest records bind to the frozen files |
| `-summary.csv`, `-choices.csv` | All estimates with paired intervals and actual costs, and every selected index with its retest score |
| `-tasks.jsonl.gz` | Selected tasks for TTE at 32 calibration pairs. Two holdouts give 3,600 records, including repeated variants |
| `-transfer.json`, `-effects.json`, `-coverage.json` | Agreement across agents, variation within each menu, finite measurement noise and undefined cases |
| `-costs.json`, `-decisions.json`, `-reference.json`, `-robust.json` | Budget contrasts, decision changes, the zero-score diagnostic and sensitivity checks |

Use `agent` for leaving out one model or `family` for leaving out both sizes of a family. Replace `macro` with `q4`, `q8`, `l3`, `l8`, `g4` or `g12` to inspect one model. Parent and edit indices are zero-based. Each model attempts each version eight times per round. The main deviation is the mean absolute distance of the selected retest rates from 0.5. A hit means two to six successes inclusive. Intervals use 10,000 paired resamples of original tasks with scores, predictions and choices fixed.

Each cost is for one target and one fold. For 32 pairs, shopping uses 832 target attempts and household tasks use 576. Evaluation costs a further 320 or 160 attempts. Under family holdout the fitted source models use 80,640 or 21,120 training attempts. Methods that use measured source results on the new tasks report this extra access separately. Summing costs across methods would double count many episodes.

## Rebuild the paper

The [English source directory](../../paper/tte_acl/README.md) includes the four vector figures, references and ACL style files. Use pdfLaTeX and BibTeX. For the checked build, install TeX Live, create a Python 3.11 virtual environment and install [paper requirements](../../requirements/tte-paper.txt). From that environment run the following commands.

```bash
python paper/tte_tables.py --check
python paper/tte_zh_tables.py
python paper/tte_build_acl.py --overleaf TTE-ACL-Overleaf.zip
```

The last command packages 15 files and compiles the exact extracted ZIP. To regenerate all figures and the Chinese manuscript, install DejaVu Sans and Serif, Noto Sans and Serif CJK SC, fontconfig, Pango and HarfBuzz with subsetting support. Then run `python paper/tte_figures.py`, `python paper/tte_render.py` and `python paper/tte_word.py`. The Word builder checks reading order and text, every cell in all 14 tables, six editable equations, four plots, internal citations and external links. The four plots are embedded at high resolution. Their vector sources are included alongside the paper. The paper’s analysis timeline distinguishes the frozen comparisons from later diagnostics.

The [manifest](manifest.json) records model revisions, prompt text, decoding settings and library versions. Recollecting trajectories requires independent access to the model weights, catalogs and simulator assets under their respective terms. For collection on four GPUs use a separate working copy as described in the [full guide](README.md). Never mix a new collection with an archived selection lock.
