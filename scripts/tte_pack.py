"""Package the TTE paper and analysis, raw trajectories, or score-free tasks."""

import argparse
import ast
import hashlib
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from paper.tte_build_acl import files as acl_files
from tgte.core import read
from tgte.tte_pool import R, W


def dependencies(starts):
    """Include the local module closure, including conditional simulator imports."""
    queue = list(starts)
    paths = set()
    while queue:
        path = queue.pop()
        if path in paths:
            continue
        paths.add(path)
        root = ast.parse(path.read_text())
        for node in ast.walk(root):
            if isinstance(node, ast.ImportFrom):
                imports = [node.module or ""]
                if node.module in {"scripts", "tgte", "paper"}:
                    imports.extend(node.module + "." + x.name for x in node.names)
            elif isinstance(node, ast.Import):
                imports = [x.name for x in node.names]
            else:
                continue
            for mod in imports:
                if not mod.startswith(("scripts.", "tgte.", "paper.")):
                    continue
                source = Path(*mod.split(".")).with_suffix(".py")
                if source.is_file():
                    queue.append(source)
    return paths


def documents():
    entries = [
        "AGENT.md",
        "GOAL.md",
        "configs/excluded-goals.json",
        "pyproject.toml",
        "tgte/__init__.py",
        "tgte/native.py",
        "scripts/__init__.py",
        "scripts/download.py",
        "scripts/env_python.sh",
        "scripts/prepare_webshop.py",
        "scripts/webshop_index.sh",
        "scripts/runtime.sh",
        "scripts/tte.sh",
        "scripts/tte-four.sh",
        "scripts/tte-reproduce.sh",
        "scripts/tte_cases.html",
        "scripts/tte_dashboard.html",
        "tests/test_tte.py",
        "paper/TTE.pdf",
        "paper/TTE.docx",
        "paper/TTE-ACL.pdf",
        "paper/tte.md",
        "requirements/alfworld.txt",
        "requirements/webshop.txt",
        "requirements/inference.txt",
        "results/lete/verified.json.gz",
        "results/lete/web-table.json",
        "results/lete/split.json",
        "results/lgte/episodes.csv",
        "results/lgte/selection.json",
    ]
    files = set(map(Path, entries))
    files.update(p.relative_to(Path.cwd()) for p in acl_files())
    for pattern in [
        "tgte/tte_*.py",
        "scripts/tte_*.py",
        "results/tte/*",
        "docs/experiment/*-tte-*.md",
        "paper/tte*.py",
        "paper/tte*.md",
        "paper/tte*.svg",
        "paper/tte*.css",
        "paper/tte*.bib",
        "requirements/tte*.txt",
    ]:
        files.update(p for p in Path().glob(pattern) if p.is_file() and not p.name.startswith("."))
    files.update(dependencies(p for p in files if p.suffix == ".py"))
    for path in sorted(files):
        assert not path.is_symlink() and path.is_file(), path
        assert path.stat().st_size < 50_000_000, path
        if path.parent == R:
            assert path.suffix in {".json", ".csv", ".gz", ".html", ".md", ".svg", ".sha256"}, path
        yield path, path.read_bytes()
    reports = sorted(p for p in files if p.parent == Path("docs/experiment"))
    index = ["# TTE 实验记录", ""]
    for path in reports:
        title = path.read_text().splitlines()[0].lstrip("# ")
        index.append(f"- {path.name[:10]} [{title}]({path.name})")
    yield Path("docs/experiment/README.md"), ("\n".join(index) + "\n").encode()
    guide = """# 跨 Agent 迁移任务编辑经验

[中文论文](paper/TTE.pdf) · [可编辑稿](paper/TTE.docx) · [英文论文](paper/TTE-ACL.pdf) · [实验总结](docs/experiment/2026-12-31-tte-summary.md) · [离线结果](results/tte/index.html) · [逐题对照](results/tte/cases.html) · [复现指南](results/tte/README.md) · [English replication guide](results/tte/REPLICATION.md) · [逐项记录](docs/experiment/README.md) · [无成绩任务包](results/tte/TASKS.md) · [原设计](GOAL.md)

中文稿的源文是 [tte.md](paper/tte.md)。[英文稿](paper/tte_acl/main.tex) 可用 pdfLaTeX 和 BibTeX 编译。每道题的主方法输出在 `results/tte/web-tasks.jsonl.gz` 和 `results/tte/alf-tasks.jsonl.gz`。原题与各个改法的逐次成绩、选择和成本均单列保存。

在解压后的 TTE 目录运行以下命令，从成绩表在 CPU 上重建预测、选题、区间和论文表格。使用 Linux 与 Python 3.11。

```bash
sha256sum --quiet -c SHA256SUMS
python3.11 -IS scripts/tte_verify.py
python3.11 -m venv .venv-tte
.venv-tte/bin/python -m pip install -r requirements/tte-offline.txt pytest
source scripts/runtime.sh
.venv-tte/bin/python -m pytest -q tests/test_tte.py
bash scripts/tte-reproduce.sh
```

用 `.venv-tte/bin/python -m scripts.tte_pack TTE-tasks.zip --tasks` 单独导出不含成绩、预测和参考路径的指令与选题记录。按原设计公式生成的任务在其中的 `tasks/web/structural-32.jsonl` 和 `tasks/alf/structural-32.jsonl`。

完整轨迹单独打包。可使用合并包，或使用购物与家务两个分包。将代码和轨迹解压至同一父目录，合并 TTE 文件夹后，改用 `bash scripts/tte-reproduce.sh --trajectories` 可先从动作与观察重算逐次得分。此过程无需下载权重。通过原生模拟器重新执行动作的步骤见复现指南。

此包包含 TTE 代码及其用到的旧模块和先导输入。GOAL.md 为研究设计的只读快照，历史文件中的链接可能指向完整仓库中的其他实验。重跑推理时，模型权重、原生模拟器、商品库和房间数据需按各自的授权准备。
"""
    yield Path("README.md"), guide.encode()


def trajectories(environment=None):
    sizes = {"web": 2520, "alf": 888}
    envs = list(sizes) if environment is None else [environment]
    n = 0
    for env in envs:
        for stage in ["base", "table", "rebase", "retest"]:
            d = read(R / f"{env}-{stage}.json")
            for alias, policy in d["policies"].items():
                for fname, expected in policy["files"].items():
                    p = W / env / stage / alias / fname
                    data = p.read_bytes()
                    assert hashlib.sha256(data).hexdigest() == expected, p
                    yield p, data
                    n += 1
    assert n == sum(sizes[env] for env in envs)
    if environment:
        guide = f"""# TTE · {"WebShop" if environment == "web" else "ALFWorld"}

本包为 {n:,} 个原始批次。与代码包解压至同一父目录后，在 TTE 目录运行 `sha256sum --quiet -c TRAJECTORIES-{environment}.sha256`。准备好轻量环境后，`bash scripts/tte-reproduce.sh --trajectories {environment}` 从本包重算该环境的成绩，另一环境直接用已发布的成绩表，再复现两环境分析。合并两个环境分包后，使用 `bash scripts/tte-reproduce.sh --trajectories` 复查全部轨迹。

Extract this archive and the code archive to the same parent directory. Use the instructions in `results/tte/REPLICATION.md` to verify the logs. The combined archive and the pair of environment archives contain identical episode batches.
"""
        yield Path(f"TRAJECTORIES-{environment}.md"), guide.encode()
        return
    yield (
        Path("TRAJECTORIES.md"),
        """# 原始轨迹

将此包和论文代码包解压至同一父目录，二者的 TTE 文件夹合并。模型生成与环境观察保存在 runs/tte 下，按环境、阶段、模型和批次划分。每批为 gzip 压缩的 JSON，标明模型版本、采样配置、设备、种子和动作。复查原始文件可运行 `sha256sum -c TRAJECTORIES.sha256`。准备好原生模拟器后可用 `bash scripts/tte.sh replay` 进行完整回放。原始轨迹留在本地。
""".encode(),
    )


def add(z, path, data):
    assert not path.is_absolute() and ".." not in path.parts
    item = ZipInfo("TTE/" + str(path), date_time=(2026, 12, 31, 0, 0, 0))
    item.create_system = 3
    item.external_attr = (0o100755 if path.suffix == ".sh" else 0o100644) << 16
    item.compress_type = ZIP_STORED if path.suffix in {".pdf", ".docx", ".gz"} else ZIP_DEFLATED
    z.writestr(item, data)


def build(out, raw=False, environment=None, tasks=False):
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks remain active.")
    if out.suffix.lower() != ".zip":
        raise ValueError("Output must be a ZIP archive")
    if tasks and raw:
        raise ValueError("Task and trajectory archives are separate")
    if environment is not None and (not raw or environment not in ("web", "alf")):
        raise ValueError("An environment selects a subset of the trajectory archive only")
    if tasks:
        from scripts.tte_tasks import task_files

        payload = task_files()
        checksum = Path("TASKS.sha256")
    else:
        audit = read(R / "audit.json")
        assert audit["unique_seeds"] == 508800
        payload = trajectories(environment) if raw else documents()
        suffix = f"-{environment}" if environment else ""
        checksum = Path(f"TRAJECTORIES{suffix}.sha256" if raw else "SHA256SUMS")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".zip.tmp")
    files = {}
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=7) as z:
        for path, data in payload:
            assert path not in files
            files[path] = hashlib.sha256(data).hexdigest()
            add(z, path, data)
        add(z, checksum, "".join(f"{h}  {p}\n" for p, h in files.items()).encode())
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        for path, h in files.items():
            assert hashlib.sha256(z.read("TTE/" + str(path))).hexdigest() == h
    os.replace(tmp, out)
    print(out, len(files), "checked files", out.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--trajectories", action="store_true")
    mode.add_argument("--tasks", action="store_true", help="Export score-free instructions and assignments")
    p.add_argument("--environment", choices=("web", "alf"))
    args = p.parse_args()
    if args.environment and not args.trajectories:
        p.error("Use --environment with --trajectories")
    build(args.out, args.trajectories, args.environment, tasks=args.tasks)
