"""Make verified local archives without copying base weights or optimizer states."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import stat
import zipfile
from collections import defaultdict
from pathlib import Path

from tgte.exposure import table
from tgte.identity import file_hash
from tgte.io import load
from tgte.study import ROOT, RUNS, protocol


def material():
    for name in (
        "GOAL.md",
        "README.md",
        ".gitignore",
        ".gitattributes",
        "pyproject.toml",
        "docs/goal-start-selection.md",
        "docs/protocol.md",
        "docs/mechanism.md",
    ):
        yield ROOT / name
    for folder in ("tgte", "scripts", "tests", "requirements", "reporting", "configs", "results"):
        for p in (ROOT / folder).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith((".tmp", ".pyc")):
                yield p
    yield from (ROOT / "docs/report").glob("TGTE-*")


def validate(root, filename, digest):
    source = root / filename
    if not source.is_file() or file_hash(source) != digest:
        raise ValueError(f"Hash mismatch for {source}")


def trace_sources():
    # Allowlist the official datasets and named experimental conditions.
    # This excludes any interrupted runs, smoke tests, caches and pilot data.
    for size in protocol()["models"]:
        for env in protocol()["envs"]:
            root = RUNS / size / env
            for name in ["train", "nominations", "test", *(["extended"] if env == "sciworld" else [])]:
                yield from root.joinpath(name).rglob("*.json*")
            for arm in ["self", "reference", "deferred"]:
                directory = root / arm
                for leaf in ["starts.json.gz", "selection.json", "evidence.json.gz", "source.json"]:
                    if (directory / leaf).exists():
                        yield directory / leaf
                yield from (directory / "probes").glob("*.json.gz")
    for item in adapters():
        loc = ROOT / item["path"]
        directory = loc.parent
        for leaf in ["complete.json", "identity.json", "config.json"]:
            yield directory / leaf
        for part in ["episodes", "steps", "test", "extended"]:
            yield from (directory / part).rglob("*.json*")
    for name in ["alf_equivalence.json", "sci_mismatches.json", "sci_mismatches_extended.json"]:
        yield RUNS / "logs" / name
    if (ROOT / "results/execution.json").exists():
        yield RUNS / "logs/jobs/workflow.jsonl"
    yield from (RUNS / "logs").glob("replay_*_4b-8b.json")
    yield from (RUNS / "checks").glob("solutions-*.json")
    yield from (RUNS / "checks/reissued").glob("*.json.gz")
    if (ROOT / "results/cache_recovery.json").exists():
        for leaf in ["source.json", "before_batch_18.safetensors"]:
            yield RUNS / "checks/hotfix/first" / leaf
    if (ROOT / "results/stability/summary.json").exists():
        from scripts.repeat import repeat_jobs

        stability = load(ROOT / "results/stability/summary.json")
        repeated = repeat_jobs(stability["scope"])
        assert stability["evaluations"] == len(repeated)
        for job in repeated:
            assert job.done()
            yield from job.output.parent.rglob("*.json*")


def adapters():
    for root in [ROOT / "results", ROOT / "results/deferral"]:
        if not (root / "summary.json").exists():
            continue
        assert load(root / "audit.json")["full"]
        data = load(root / "summary.json")
        records = list(table(root / "adapter_index.csv"))
        assert len(records) == len(data["training"])
        by_id = {(r["model"], r["env"], r["arm"], r["seed"]): r["final_adapter"] for r in data["training"]}
        for r in records:
            assert r["state_digest"] == by_id.pop((r["model"], r["env"], r["arm"], int(r["seed"])))
            loc = (ROOT / r["path"]).resolve()
            assert loc.is_relative_to(RUNS) and loc.name == "adapter"
            yield r
        assert not by_id


def packed(target, sources):
    """Preserve executable bits and original bytes, use reproducible ZIP metadata."""
    items = sorted(set(sources))
    assert items
    tmp = target.with_suffix(".tmp")
    digest = []
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2, allowZip64=True
    ) as archive:
        for path in items:
            assert path.is_file() and not path.is_symlink() and not path.name.endswith(".tmp"), path
            rel = path.relative_to(ROOT).as_posix()
            header = zipfile.ZipInfo(rel, (2026, 12, 29, 0, 0, 0))
            header.external_attr = (stat.S_IFREG | (0o755 if os.access(path, os.X_OK) else 0o644)) << 16
            data = path.read_bytes()
            kind = zipfile.ZIP_STORED if path.suffix in (".pdf", ".pptx", ".gz") else zipfile.ZIP_DEFLATED
            level = 6 if path.suffix == ".safetensors" else 2
            archive.writestr(header, data, compress_type=kind, compresslevel=level)
            digest.append(hashlib.sha256(data).hexdigest() + "  " + rel)
        header = zipfile.ZipInfo(target.stem + ".sha256", (2026, 12, 29, 0, 0, 0))
        archive.writestr(header, "\n".join(digest) + "\n")
    with zipfile.ZipFile(tmp) as archive:
        assert len(archive.namelist()) == len(items) + 1 and archive.testzip() is None
        for entry in digest:
            expected, name = entry.split("  ", 1)
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected
    os.replace(tmp, target)
    print(target.name, len(items), "files", f"{target.stat().st_size / 1e6:.2f} MB", flush=True)


def weights(out):
    categories = defaultdict(list)
    for r in adapters():
        loc = ROOT / r["path"]
        validate(loc, "adapter_model.safetensors", r["weights_sha256"])
        validate(loc, "adapter_config.json", r["config_sha256"])
        categories[r["model"], r["arm"]].extend(
            [loc / "adapter_model.safetensors", loc / "adapter_config.json"]
        )
    for (model, arm), files in categories.items():
        packed(out / f"TGTE-{model.upper()}-{arm}.zip", files)


def write_checksums(out):
    extensions = {".pdf", ".html", ".md", ".pptx", ".zip", ".bundle"}
    paths = sorted(x for x in out.glob("TGTE-*") if x.is_file() and x.suffix in extensions)
    assert paths
    (out / "TGTE-SHA256.txt").write_text("".join(file_hash(x) + "  " + x.name + "\n" for x in paths))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--parts",
        nargs="+",
        choices=["source", "traces", "weights", "reports", "hashes"],
        default=["source", "traces", "weights", "reports", "hashes"],
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if not __debug__ or not load(ROOT / "results/audit.json")["full"]:
        raise RuntimeError("Run the full audit before creating the final archives")
    if "source" in args.parts:
        packed(args.out / "TGTE-project.zip", material())
    if "traces" in args.parts:
        packed(args.out / "TGTE-trajectories.zip", trace_sources())
    if "weights" in args.parts:
        weights(args.out)
    if "reports" in args.parts:
        for page in (ROOT / "docs/report").glob("TGTE-*"):
            shutil.copyfile(page, args.out / page.name)
    if "hashes" in args.parts:
        write_checksums(args.out)
