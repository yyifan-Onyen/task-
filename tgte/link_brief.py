"""Build the standalone WebShop brief from replayed results. No catalog or GPU needed."""

import csv
from collections import Counter
from html import escape

from tgte.core import N, load_spec, read
from tgte.link_pool import RESULT
from tgte.link_report import LABELS, POLICIES, contrast, pct, points
from tgte.linked import money, question

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f6f7f3;color:#193441;font:16px/1.65 system-ui,sans-serif;
font-variant-numeric:tabular-nums}main{max-width:1020px;margin:auto;padding:32px 5% 56px}
header{border-top:5px solid #09685f;padding-top:12px}small,footer,.muted{color:#4d626d;font-size:14px}
h1{font-size:clamp(24px,3.8vw,38px);line-height:1.35;letter-spacing:-.02em;margin:12px 0}
h2{font-size:22px;margin:0}p{margin:8px 0 12px}section{margin-top:32px}
.flex{display:flex;align-items:center;gap:8px 14px;flex-wrap:wrap;justify-content:space-between}
.card{background:white;border:1px solid #d6e0df;border-radius:12px;padding:18px 22px;margin-top:12px}
select,input{font:inherit;color:inherit;background:white;border:1px solid #aebdbe;padding:6px;border-radius:5px;
max-width:100%;min-width:0}label{max-width:100%;font-size:15px}select{font-weight:550}
.rate{display:grid;grid-template-columns:158px 1fr 72px;gap:10px;align-items:center;padding:6px 0}
.rate b{text-align:right}.track{background:#edf1f0;border-radius:4px;overflow:hidden}
.track i{display:block;height:16px;background:#7692a5}.link i{background:#076d62}.split i{background:#b46731}
.link{color:#075b53;font-weight:700}.split,.flag{color:#88420f}strong{color:#075b53}
hr{border:none;border-top:1px solid #dde4e3;margin:14px 0}.compare{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.compare b{display:block;font-size:20px}.compare small{display:block}
details{border-bottom:1px solid #d1dbd9}summary{cursor:pointer;padding:12px 0}
summary:hover,summary:focus-visible{background:#ebf1ef}summary small{float:right}summary em{font-style:normal;
font-size:13px;border:1px solid #c8d3cf;border-radius:4px;margin-left:6px;padding:1px 5px}
details[open] summary{font-weight:700}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.65 system-ui;
background:white;border-left:3px solid #79a49c;padding:12px}footer{margin-top:30px;overflow-wrap:anywhere}
@media(max-width:610px){main{padding:18px 14px 38px}.card{padding:14px}.rate{grid-template-columns:82px 1fr 64px;
font-size:14px;gap:6px}.rate small{display:block;font-size:12px}.compare{grid-template-columns:1fr;gap:8px}
summary small{display:block;float:none;margin-left:18px}summary{font-size:14px}}
@media print{body{background:white}main{padding:0}section,.card,details{break-inside:avoid}#groups{break-inside:auto}
label{display:none}select{appearance:none;border:none}}
"""
SCRIPT = """
const pick = id => document.getElementById(id);
function update() {
  const model = pick('model').value, filter = pick('filter').value;
  document.querySelectorAll('[data-policy]').forEach(el => el.hidden = el.dataset.policy !== model);
  const search = pick('search').value.toLowerCase().trim();
  let n = 0;
  document.querySelectorAll('details').forEach(el => {
    el.hidden = !(el.dataset.kind.split(' ').includes(filter) && el.textContent.toLowerCase().includes(search));
    if (!el.hidden) n++;
  });
  pick('matches').textContent = '显示 ' + n + ' 组';
}
for (const id of ['model','filter','search']) pick(id).addEventListener('input',update);
update();
"""
TITLES = {"mean": "四模型均值", **LABELS}


def view(m, body):
    hidden = " hidden" if m != "mean" else ""
    return f'<div data-policy="{m}"{hidden}>{body}</div>'


def comparison(d, reverse=False):
    a, b = d["ci95"]
    v = d["estimate"]
    if reverse:
        a, b, v = -b, -a, -v
    return f"<b>{points(v):+.2f} 个百分点</b><small>95% 区间 [{points(a)}, {points(b)}]</small>"


def panel(m, summary):
    data = summary["models"]
    if m == "mean":
        rates, diffs = summary["mean_rates"], summary["mean_differences"]
        counts = sum((Counter(data[p]["outcomes"]["link"]) for p in POLICIES), Counter())
    else:
        rates, diffs = data[m]["rates"], data[m]["differences"]
        counts = Counter(data[m]["outcomes"]["link"])
    bars = []
    for arm, name in [
        ("separate", "独立乘积"),
        ("join", "只拼接"),
        ("loose", "宽松总价"),
        ("link", "共享总价"),
        ("split", "逐件限价"),
    ]:
        rate = pct(rates[arm])
        bars.append(
            f'<div class="rate {arm}"><span>{arm.title()} <small>{name}</small></span>'
            f'<div class="track"><i style="width:{rate}"></i></div><b>{rate}</b></div>'
        )
    return view(
        m,
        f"""<div class="card">{"".join(bars)}<hr>
    <div class="compare"><div>Loose − Link {comparison(diffs["loose-link"])}</div>
    <div>Link − Split {comparison(diffs["split-link"], True)}</div></div><hr>
    Link 共 {sum(counts.values()):,} 次作答，成功 <strong>{counts["success"]:,}</strong> 次，
    未买完 {counts["incomplete"]:,} 次，单件合格但超总价 {counts["over_total"]:,} 次，
    单件不合格 {counts["wrong_item"]:,} 次。</div>""",
    )


def groups(spec, summary, flagged):
    with (RESULT / "main/scores.csv").open() as f:
        scores = {(r["policy"], r["group"], r["arm"]): int(r["success"]) for r in csv.DictReader(f)}
    links = {v["group"]: v for v in spec["variants"] if v["arm"] == "link"}
    for i, g in enumerate(spec["groups"], 1):
        key = g["group"]
        zero = key in summary["all_zero"]
        note = flagged.get(key)
        kind = f"all {'flagged' if note else 'clear'} {'zero' if zero else 'solved'}"
        tags = ('<em class="flag">标题疑点</em>' if note else "") + ("<em>全零</em>" if zero else "")
        reason = f'<p class="flag">{escape(note)}</p>' if note else ""
        counts = []
        wins = {}
        for m in TITLES:
            models = POLICIES if m == "mean" else (m,)
            totals = {a: sum(scores[p, key, a] for p in models) for a in ("join", "loose", "link", "split")}
            wins[m] = totals["link"]
            label = "　".join(f"{a.title()} {n}/{len(models) * N}" for a, n in totals.items())
            counts.append(view(m, f"<p><strong>{TITLES[m]}</strong>　{label}</p>"))
        assert (wins["mean"] == 0) == zero
        yield f"""<details data-kind="{kind}"><summary>{i:02}　{key}{tags}
        <small>总价上限 {money(g["total"])}　Link 共成功 {wins["mean"]}/{len(POLICIES) * N} 次</small></summary>
        {reason}{"".join(counts)}<pre lang="en">{escape(question(links[key]))}</pre>
        <p>Split 分配为 {money(g["caps"][0])} 和 {money(g["caps"][1])}。
        在已知商品中，Link 允许 {g["feasible"]:,} 种组合，Split 允许 {g["split_feasible"]:,} 种。</p></details>"""


def render():
    path = RESULT / "main"
    spec = load_spec(path / "frozen.json")
    s = read(path / "summary.json")
    replay = read(path / "replay.json")["replayed"]
    sensitivity = read(path / "sensitivity.json")
    flagged = {
        cells[2].strip(): cells[3].strip()
        for line in (RESULT / "inspection.md").read_text().splitlines()
        if line.startswith("| ") and line[2].isdigit()
        for cells in [line.split("|")]
    }
    clean = sensitivity["without_flagged"]
    assert set(clean["groups"]) == {g["group"] for g in spec["groups"]} - flagged.keys()
    assert sum(m["cost"]["episodes"] for m in s["models"].values()) == replay["episodes"]
    options = "".join(f'<option value="{m}">{title}</option>' for m, title in TITLES.items())
    rates = s["mean_rates"]
    adj = s["mean_differences"]["loose-link-zero-adjusted"]
    clean_delta = clean["differences"]["split-link"]
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>LinkTask · WebShop 两件购物实验</title><style>{STYLE}</style>
    <main><header><div class="flex"><strong>LinkTask　/　WebShop</strong><small>主实验　·　两件商品　·　λ = 0.25</small></div>
    <h1>收紧总价降低了成功率，逐件限价更难</h1>
    <p>四个模型在宽松预算下的平均成功率为 {pct(rates["loose"])}，收紧共享总额后降至
    <strong>{pct(rates["link"])}</strong>。将相同总额拆成每件的价格上限后，成功率进一步降至
    {pct(rates["split"])}。这轮实验没有证据表明，统筹两件商品本身增加了难度。</p>
    <small>{s["groups"]} 组独立题目　·　4 个冻结模型　·　{replay["episodes"]:,} 次作答　·　{replay["steps"]:,} 个动作均通过回放</small>
    </header><section><div class="flex"><h2>各版本成功率</h2>
    <select aria-label="选择评测模型" id="model">{options}</select></div>
    {"".join(panel(m, s) for m in TITLES)}
    <p class="muted">每个模型每版作答 8 次。Separate 先在组内将两道原题独立复测的成功率相乘，再取均值。其余版本均限 24 步。
    区间按组配对重采样 10,000 次。第二项以 Link 减 Split 表示，正值表示共享预算更容易。</p></section>
    <section><h2>哪些题会影响结论</h2>
    <p><strong>{len(s["all_zero"])} 组全零。</strong> 每组的四个模型共尝试 32 次，均未完成 Link。
    保留全部题组，把这些组的差值改计为零后，Loose 减 Link 仍为 {contrast(adj)} 个百分点。</p>
    <p><strong>{len(flagged)} 组的最低价商品有疑点。</strong> 例如，遥控器的标题提到 DVD 播放器，因而通过词面检查。
    剔除有疑点的组后，剩余 {clean["n"]} 组的 Link 减 Split 为 {points(-clean_delta["estimate"])} 个百分点，
    95% 区间 [{points(-clean_delta["ci95"][1])}, {points(-clean_delta["ci95"][0])}] 跨过零，无法确定哪种更难。
    这项标题复核由助手完成，仍需独立人工核查。</p></section>
    <section id="groups"><h2>逐组核查</h2><p class="muted">展开可查看英文题面、限价和所选模型的成功次数。
    行首摘要始终汇总四个模型。筛选只作用于下方列表。</p>
    <div class="flex"><label>范围 <select id="filter"><option value="all">全部组</option>
    <option value="zero">Link 全零</option><option value="solved">Link 有成功</option>
    <option value="flagged">标题疑点</option><option value="clear">未标记疑点</option></select></label>
    <input id="search" type="search" placeholder="搜索题号、英文词或疑点" aria-label="搜索题目">
    <small aria-live="polite" id="matches"></small></div><hr>
    {"".join(groups(spec, s, flagged))}</section>
    <footer>筛选模型为 Qwen3-8B 原版。先导在 λ=0.25 时有 8/20 组成功，放宽至 0.125 后有 11/20 组成功。
    主实验恢复预设的 0.25，并使用另外四个模型。全部价格区间取较高端点，成功按公开短语、标题和价格要求判定。
    每组验证了两条购买路径。报告仅包含已核验的主实验。<br>回放批次的 SHA-256 汇总值　{read(path / "replay.json")["files_sha256"]}</footer>
    </main><script>{SCRIPT}</script></html>"""


if __name__ == "__main__":
    (RESULT / "index.html").write_text(render(), encoding="utf-8")
