"""Generate matched, vector English and Chinese figures directly from the released panels."""

import json
import os
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "1798675200")
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, ticker

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "tte"
ENVS = ("web", "alf")
TITLES = ("WebShop", "ALFWorld")
MODELS = ("q4", "q8", "l3", "l8", "g4", "g12", "macro")
LABELS = ["Qwen3 4B", "Qwen3 8B", "Llama 3.2 3B", "Llama 3.1 8B", "Gemma 3 4B", "Gemma 3 12B"]
TEAL = "#006b70"
ORANGE = "#b34b14"
SLATE = "#505a91"
GRAY = "#5d6875"
INK = "#142b3c"
GRID = "#dce4e8"
PAPER = "#ffffff"
CJK = "Noto Sans CJK SC"
W = 6.28
ZH = False


def load(env, kind):
    return json.loads((RESULTS / f"{env}-{kind}.json").read_text())


def table(env, k=32, agent="macro"):
    return panels[env]["family"]["budgets"][str(k)][agent]


def tr(en, zh):
    return zh if ZH else en


def setup(chinese):
    global ZH, CJK
    ZH = chinese
    if chinese:
        local = HERE.parent / "data/report/noto/usr/share/fonts/opentype/noto"
        if local.exists():
            for f in sorted(local.glob("NotoSansCJK*.ttc")):
                font_manager.fontManager.addfont(str(f))
        names = [f.name for f in font_manager.fontManager.ttflist]
        for face in (
            "Noto Sans CJK SC",
            "Noto Sans CJK JP",
            "Noto Sans SC",
            "Microsoft YaHei",
            "PingFang SC",
            "Source Han Sans SC",
        ):
            if face in names:
                CJK = face
                break
        else:
            raise RuntimeError("Install Noto Sans CJK before rendering the Chinese figures")
    mpl.rcParams.update(
        {
            "font.family": ["DejaVu Sans", CJK] if chinese else ["DejaVu Sans"],
            "font.size": 8.35,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "axes.labelsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.axisbelow": True,
            "axes.titlesize": 9.7,
            "axes.titleweight": "bold",
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 4,
            "ytick.major.pad": 4,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "butt",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "TTE",
            "legend.frameon": False,
            "legend.fontsize": 8.1,
            "axes.unicode_minus": True,
        }
    )


def pair(fig, bounds):
    axes = []
    for i, coords in enumerate(bounds):
        ax = fig.add_axes(coords)
        ax.set_title(f"({chr(97 + i)})  {TITLES[i]}", pad=7, loc="left", color=INK)
        axes.append(ax)
    return axes


def emit(fig, stem, alt):
    if ZH:
        path = HERE / ("tte-" + stem + ".svg")
        fig.savefig(path, format="svg", metadata={"Title": alt, "Date": None, "Creator": "TTE"})
        data = path.read_text().replace("Noto Sans CJK JP", "Noto Sans CJK SC")
        path.write_text("\n".join(line.rstrip() for line in data.splitlines()) + "\n")
    else:
        path = HERE / "tte_acl" / (stem + ".pdf")
        fig.savefig(
            path,
            format="pdf",
            metadata={"Title": alt, "Creator": "TTE", "Author": "", "CreationDate": None, "ModDate": None},
        )
    plt.close(fig)
    print(path.name, path.stat().st_size)


def key(fig, handles, labels, cols, spacing=1.5, top=1.01):
    fig.legend(
        handles,
        labels,
        ncol=cols,
        loc="upper center",
        bbox_to_anchor=(0.5, top),
        handlelength=2.1,
        handletextpad=0.45,
        columnspacing=spacing,
        borderaxespad=0.25,
    )


def budget():
    fig = plt.figure(figsize=(W, 2.52))
    axes = pair(fig, [(0.107, 0.22, 0.397, 0.551), (0.57, 0.22, 0.397, 0.551)])
    styles = {
        "tte": (TEAL, "o", "-", "TTE"),
        "target": (SLATE, "s", (0, (4, 2)), tr("Target only", "仅目标训练")),
        "probe_random": (GRAY, "^", (0, (1.5, 1.5)), tr("Random trials", "随机排序试做")),
        "probe_shared": (ORANGE, "D", "-", tr("Shared + trials", "共享排序试做")),
    }
    for env, ax in zip(ENVS, axes, strict=True):
        handles = []
        b = [table(env, k) for k in (0, 8, 16, 32, 64)]
        costs = [z["tte"]["cost_per_fold"]["target"] for z in b]
        ax.axvline(costs[3], lw=0.9, color="#99a9b5", ls=(0, (3, 3)), zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for m, (color, shape, ls, label) in styles.items():
            assert costs == [z[m]["cost_per_fold"]["target"] for z in b]
            yy = [z[m]["deviation"]["point"] for z in b]
            (p,) = ax.plot(
                costs,
                yy,
                lw=1.65 if m in ("tte", "probe_shared") else 1.25,
                color=color,
                marker=shape,
                markersize=5 if m == "tte" else 4.3,
                markeredgecolor=PAPER if m in ("tte", "probe_shared") else color,
                markeredgewidth=0.6 if m in ("tte", "probe_shared") else 0.9,
                markerfacecolor=PAPER if m in ("probe_random", "target") else color,
                linestyle=ls,
                label=label,
            )
            handles.append(p)
        ax.set_ylim(0.350, 0.466)
        ax.set_yticks(np.arange(0.36, 0.461, 0.02))
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        ax.set_xticks(costs)
        ax.tick_params(axis="x", labelsize=8)
        ax.get_xticklabels()[3].set_fontweight("bold")
        ax.set_xlim(costs[0] - 0.048 * np.ptp(costs), costs[-1] + 0.048 * np.ptp(costs))
    axes[0].set_ylabel(tr("Mean absolute deviation", "平均绝对偏差"))
    key(fig, handles, [v[-1] for v in styles.values()], 4, 1.4)
    fig.text(
        0.53,
        0.025,
        tr("Target episodes per agent and fold", "每个目标模型每折的作答次数"),
        ha="center",
        fontsize=9,
    )
    emit(fig, "allocation", tr("Difficulty control across target budgets", "不同目标作答次数下的难度偏差"))


def whisker(ax, stats, y, color, marker="o", size=4.8):
    x = stats["point"]
    lo, hi = stats["ci95"]
    ax.plot([lo, hi], [y, y], color=color, lw=1.4, solid_capstyle="butt")
    ax.vlines([lo, hi], y - 0.09, y + 0.09, colors=color, lw=0.82)
    (p,) = ax.plot(x, y, marker=marker, ms=size, color=color, mec=PAPER, mew=0.6, lw=1.4)
    return p


def common_axis(ax, names, xmin, xmax, ticks):
    ax.set_ylim(len(names) - 0.44, -0.55)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlim(xmin, xmax)
    ax.set_xticks(ticks)
    ax.grid(axis="x", color=GRID, lw=0.62)
    ax.axvline(0, color="#7d8a97", lw=1, zorder=1)
    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, pos: "0" if abs(x) < 1e-8 else f"{x:+.2f}".replace("-", "−"))
    )
    ax.tick_params(axis="x", labelsize=8)


def agent_gaps():
    fig = plt.figure(figsize=(W, 3.05))
    axes = pair(fig, [(0.171, 0.184, 0.366, 0.625), (0.60, 0.184, 0.366, 0.625)])
    for col, (env, ax) in enumerate(zip(ENVS, axes, strict=True)):
        labels = [*LABELS, tr("Mean", "六模型平均")]
        common_axis(ax, labels, -0.066, 0.066, [-0.06, -0.03, 0, 0.03, 0.06])
        if col:
            ax.tick_params(labelleft=False)
        else:
            ax.get_yticklabels()[-1].set_fontweight("bold")
        ax.axhspan(5.5, 6.45, color="#edf3f5", zorder=-5)
        for j, a in enumerate(MODELS):
            z = table(env, agent=a)
            h1 = whisker(ax, z["target"]["tte_minus"]["deviation"], j - 0.17, SLATE, "s")
            h2 = whisker(ax, z["probe_shared"]["tte_minus"]["deviation"], j + 0.17, ORANGE, "D")
    key(
        fig,
        [h1, h2],
        [
            tr("TTE minus target only", "TTE 减仅目标训练"),
            tr("TTE minus shared + trials", "TTE 减共享排序试做"),
        ],
        2,
        2,
    )
    fig.text(
        0.565,
        0.024,
        tr("Paired difference in deviation   (negative favors TTE)", "配对偏差差值，负值有利于 TTE"),
        ha="center",
        fontsize=9,
    )
    emit(
        fig,
        "agent-gaps",
        tr("Paired differences in selection by held-out agent", "不同留出模型上的选题偏差差值"),
    )


def edit_types():
    fig = plt.figure(figsize=(W, 2.76))
    axes = pair(fig, [(0.166, 0.2, 0.292, 0.66), (0.664, 0.2, 0.292, 0.66)])
    web = [
        ("max_cents", "Price cap", "价格"),
        ("title", "Title", "标题"),
        ("features", "Features", "特性"),
        ("description", "Description", "描述"),
        ("option", "Option", "选项"),
        ("double", "Two rules", "双项"),
    ]
    alf = [
        ("clean", "Clean", "清洗"),
        ("heat", "Heat", "加热"),
        ("cool", "Cool", "冷却"),
        ("double", "Two states", "两项操作"),
        ("change_0", "Move", "换目的地"),
        ("change_1", "Move + one", "换地点加一项"),
        ("change_2", "Move + two", "换地点加两项"),
    ]
    for env, ax, groups in zip(ENVS, axes, [web, alf], strict=True):
        source = load(env, "effects")["family"]["groups"]
        assert set(k[0] for k in groups) == set(source)
        labels = [tr("Pooled", "全部")] + [tr(n, c) for _, n, c in groups]
        common_axis(ax, labels, -0.047, 0.047, [-0.04, 0, 0.04])
        ax.set_ylim(7.5, -0.5)
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.axhspan(-0.5, 0.5, color="#edf3f5", zorder=-5)
        if env == "alf":
            ax.axhline(4.5, color=GRID, lw=0.8)
        whisker(ax, table(env)["absolute"]["tte_minus"]["prediction_mae"], 0, INK, "D", 6.4)
        for j, (k, _, __) in enumerate(groups, 1):
            res = source[k]["results"]["macro"]["mae_tte_minus_absolute"]
            whisker(ax, res, j, TEAL, "o", 5.2)
    fig.text(
        0.53,
        0.025,
        tr("Prediction MAE of TTE minus direct success prediction", "TTE 减直接预测成功率的平均绝对误差"),
        ha="center",
        fontsize=9,
    )
    emit(fig, "edit-types", tr("Prediction error differences by edit type", "分编辑类型的预测误差差值"))


def win_counts():
    fig = plt.figure(figsize=(W, 2.38))
    axes = pair(fig, [(0.106, 0.215, 0.402, 0.538), (0.578, 0.215, 0.402, 0.538)])
    for env, ax in zip(ENVS, axes, strict=True):
        dist = load(env, "decisions")["family"]["32"]["macro"]["distribution"]
        ax.axvspan(1.5, 6.5, color="#e7f2ef", zorder=-5)
        x = np.arange(9)
        ax.set_xlim(-0.55, 8.55)
        ax.set_xticks(x)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.set_ylim(0, 83)
        bars = []
        for j, (m, color) in enumerate([("tte", TEAL), ("probe_shared", ORANGE)]):
            counts = np.array(dist[m]["histogram"])
            assert counts.sum() == (1200 if env == "web" else 600)
            bars.append(
                ax.bar(
                    x + (0.181 if j else -0.181),
                    100 * counts / counts.sum(),
                    width=0.335,
                    color=color,
                    zorder=3,
                )
            )
        ax.text(4, 64, tr("2–6 wins", "成功 2 至 6 次"), ha="center", color=TEAL, fontsize=8.5)
    key(fig, bars, ["TTE", tr("Shared + trials", "共享排序试做")], 2, 2.1)
    axes[0].set_ylabel(tr("Selected tasks (%)", "所选任务占比（%）"))
    fig.text(
        0.53,
        0.025,
        tr("Successes in eight independent evaluation episodes", "独立复测八次的成功次数"),
        ha="center",
        fontsize=9,
    )
    emit(
        fig,
        "win-counts",
        tr("Observed success counts for selected edits", "所选任务的独立复测成功次数分布"),
    )


if __name__ == "__main__":
    panels = {env: load(env, "results") for env in ENVS}
    audit = json.loads((RESULTS / "audit.json").read_text())
    assert audit["unique_seeds"] == 508800
    for chinese in (False, True):
        setup(chinese)
        budget()
        agent_gaps()
        edit_types()
        win_counts()
