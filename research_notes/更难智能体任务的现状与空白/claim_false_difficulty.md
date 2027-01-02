# Claim 2: false difficulty from selection noise when keeping "harder" edited tasks

## Has anyone reported regression to the mean, winner's curse, selection noise, fresh re-runs, or a placebo / null / no-op / identity edit?

### Takeaway
The claim is **partly refuted** (search cut-off 29 Dec 2026). The filter-noise effect has already been measured for benchmark filtering, and accept rules have already been calibrated on neutral candidates for pipeline and prompt changes. I found no task-evolution paper that passes an unchanged original through its own "accept if harder" filter, reports how often it passes, or sets its threshold from that rate.

### Cited Findings
Reading depth is given in brackets. "Searched" means the whole PDF was extracted and searched by term, with only the relevant passages read.

**Selection noise when keeping hard items**
- Anand, 9 Dec 2026 [main text read in full]: "A common way to build a hard benchmark is to keep only problems a reference model fails. When the model samples its answers, one failure is weak evidence". The same model, given fresh attempts, still solves 15–24% of the kept set on mixed pools after one failure (34% for one model on MATH-500), and 4–5% (10%) after four. "This is selection followed by regression to the mean". The design rule is 4–5 failed attempts for a 5% target. [2612.14233](https://arxiv.org/abs/2612.14233)
- The same paper shows the noise reaching another model: after one Qwen3-1.7B failure, R1-Distill-7B scores 0.406 on the kept set, against 0.745 on the full set, and 0.254 after four failures. [2612.14233](https://arxiv.org/abs/2612.14233)
- It also says: "We did not find work that measures the residual accuracy of filter-by-failure construction across models, pools and token budgets, or gives a design rule for the number of filter attempts." It has no edits, original-versus-edited comparison, agents, null edit or redundant-text control. [2612.14233](https://arxiv.org/abs/2612.14233)
- MathArena Apex [relevant passages read]: after keeping problems that four models failed in 4 attempts each, "Some problems were solved under this expanded testing, which explains the occasional non-zero average results in our table despite the fact that all problems were unsolved in the filtering run." [MathArena](https://matharena.ai/apex)
- Humanity's Last Exam [passage read]: "models exhibit non-zero accuracy. This is due to inherent noise in model inference"; the authors keep those questions and warn about "small inflections close to zero accuracy". [2501.14249](https://arxiv.org/abs/2501.14249)
- Phang et al. [searched]: adversarial filtering gives rankings "unstable and highly sensitive to the choice of adversary model" and "oversamples examples with low annotator agreement". [2111.08181](https://arxiv.org/abs/2111.08181)
- Time-horizon paper [passages read]: dropping tasks that all or no models solve "is outcome-based selection". In simulation it biases the estimate by +0.149 to +0.322, against −0.021 to +0.010 without filtering. [2611.32415](https://arxiv.org/abs/2611.32415)

**Neutral-candidate controls and calibrated accept rules, applied to things other than tasks**
- Jalaian & Dasari, 10 Dec 2026 [abstract, introduction and accept-rule table read]: across 480 re-executions, best-of-one "accepts 45.8% of identical candidates" and checking after every run accepts 11.4%, against a nominal 5%. A fixed five-run Welch test accepts 4.6%. The candidates are training-pipeline changes. [2612.15967](https://arxiv.org/abs/2612.15967)
- PACE [abstract and result passages read]: greedy acceptance of prompt edits commits "30-42% false and 10-33% harmful modifications". With no real gain available it makes 13–21 spurious commits per run (72–100% false). The proposed fix is a paired anytime-valid test. [2606.08106](https://arxiv.org/abs/2606.08106)
- Winner's Curse paper [abstract, introduction, related work and key passages read]: the final selection score of greedy prompt loops exceeds held-out accuracy by 13–20 points with 16 selection items and 1–5 points with 256. The tested acceptance rules "did not beat greedy acceptance over whole runs". [2610.09239](https://arxiv.org/abs/2610.09239)
- SIREN [abstract and introduction read]: corrects the winner's curse in adaptive benchmarking with a selection-aware repeated-split protocol. [2605.05973](https://arxiv.org/abs/2605.05973)
- Resolution Hypothesis [abstract, introduction and some result passages read]: in agent evolution, "selection is no better than random at telling them from harmful ones". [2611.23068](https://arxiv.org/abs/2611.23068)
- Placebo paper [abstract, introduction and placebo passages read]: a density-matched feedback placebo in LLM test generation. The placebo is on the feedback given to the generator, not on a task edit. [2608.19626](https://arxiv.org/abs/2608.19626)

**Fresh re-runs inside task evolution**
- BenchEvolver v2 [searched; method, results and limitations passages read]: "we re-evaluate each seed and evolved problem using k = 8 independent attempts per model. These evaluations are performed after task generation and are not used for candidate acceptance." Average Pass@1 still falls 32.4 pp on LiveCodeBench and 28.9 pp on SciCode. [2606.01286](https://arxiv.org/abs/2606.01286v2)
- RES [searched]: every seed is kept, with no accept-if-lower step, and frozen environments get one fresh attempt per model. DeepSeek falls from 82.86 to 5.71 on Claw-Eval-Live. [2610.16397](https://arxiv.org/abs/2610.16397)

**A pipeline where the problem is visible in published numbers**
- HARDEN [method, results, limitations and parts of the appendix read]: 4 generations of 11 variants per case. The returned variant is the feasible one with the lowest mean over 10 samples, and only if it scores below the original. The ten samples "are used for primary performance and uncertainty". [2609.30571](https://arxiv.org/abs/2609.30571)
- HARDEN reports an average drop of 22.7 pp and lower accuracy on 52.4% of cases. Its one-shot baselines leave average accuracy almost flat or higher (Few-Shot: −1.4, +3.9 and −0.3 pp across three domains), yet still count 12.7–13.3% of cases as reduced. The authors say those edits mostly lengthen or paraphrase the context. [2609.30571](https://arxiv.org/abs/2609.30571)
- CalibForge [searched; acceptance passages read]: "only 19% exhibit the target relation on the first probe; 96% are ultimately retained", with up to 50 rounds. [2608.06352](https://arxiv.org/abs/2608.06352)

### Inferences
- What survives is narrow: no paper searched applies a null-edit control, or a threshold calibrated on one, to paired original-versus-edited task comparisons. The method should be presented as carrying a known idea over to task edits, not as a new statistical idea.
- HARDEN's one-shot baselines behave almost like an accidental null edit: about 13% of cases look harder although the mean does not fall. This is my reading, not the paper's.
- My own simulation, not a published result: assume every edit has no effect and case success rates follow a U-shaped Beta distribution chosen so that a single comparison looks harder about 11–13% of the time. Picking the lowest non-zero of 44 ten-sample scores then marks 33–36% of cases as harder and shows a 7–8 pp drop, which vanishes on fresh samples. Real HARDEN edits exceed that (52.4%, 22.7 pp), so noise could explain part of its result but not all of it. The figure depends on the assumed distribution and on treating all 44 candidates as feasible.
- For CalibForge, an unchanged task with success rates of 0.8 (strong solver) and 0.6 (weak solver) would show "strong passes, weak fails" with probability 0.32 per probe and about 99.96% within 20 probes. High retention alone therefore cannot show that the edits did the work. The two rates are my example.
- Severity depends on effect size. Noise is serious for per-item labels, few rollouts, repeated probing and small effects. It does not explain average drops of about 30 pp that hold up on fresh runs, as in BenchEvolver.

### Gaps
- `regression to the mean`, `winner's/optimizer's curse`, `placebo`, `null edit/control` and `identity edit` had no hits in the extracted text of: BenchEvolver, TURTLE, RTE, TASTE, CalibForge, Envs-FORGE, AGNI, TRACE, EvoProbe, Harness RSI, Harbor-Index, OpenTWBench, BenchFill, AutoEnvScaling, EvoEnv, RES, RIDE, MetaBench-Harness, Code2Math, AutoBencher (2407.08351), Benchmark Self-Evolving (2402.11443), SWE-ABS (2603.00520), BeTaL (2510.25039) and others. HARDEN had none for the first two; its two hits for null/placebo/identity/no-op were unrelated prompt text. Absence of a term does not prove absence of the idea under another name.
- HARDEN does not say explicitly whether the reported ten samples are the ones used in the search. I found no description of a fresh re-run.
- Not opened: Xu et al. 2026a (self-training audited "against a measured null") and Arce 2026 (41-paper audit of omitted validity controls), both cited by 2610.09239; AgentNoiseBench (2602.11348). 2612.11203 failed to download.
- OpenReview was not searched directly, so ICLR 2027 submissions are largely unchecked.

## Which task-evolution papers evaluate on models disjoint from the generator and filter?

### Takeaway
"Rarely measured on disjoint models" is too strong. MetaBench-Harness separates them explicitly, and BenchEvolver and RES include several outside models. The criticism does hold for TURTLE, Harness RSI, HARDEN and several training-oriented pipelines.

### Cited Findings
All papers in the table were searched in full extracted text, with only relevant passages read. "None found" means none found that way.

| Paper | Generator | Filter model(s) | Evaluated on | Disjoint? | Runs per task | Uncertainty |
|---|---|---|---|---|---|---|
| [BenchEvolver v2](https://arxiv.org/abs/2606.01286v2) | GPT-5.4-mini, Gemini-3-Flash, Claude-Sonnet-4.6, Gemini-3.1-Pro | GPT-5.4-mini + Gemini-3-Flash, or GPT-5.4 + Gemini-3.1-Pro | panel models plus 8 models | Partly: 4 of the 8 took no part | 4 in filter, 8 fresh after | None found on difficulty tables |
| [MetaBench-Harness](https://arxiv.org/abs/2609.33411) | agent harness with Claude-Sonnet-5, GPT-5.4 as proxies | same proxies | DeepSeek-V3.1, Kimi-K2.5, Gemini-2.5-Flash, two R1 distills | **Yes, explicit** | zero temperature; count not established | ± for its own method only |
| [RES](https://arxiv.org/abs/2610.16397) | GPT-5.6 Sol | DeepSeek-V4.1-Flash, 3 attempts, used for stopping | 6 models | Partly: 4 of 6 | 1 fresh | None found |
| [AGNI](https://arxiv.org/abs/2609.33870) | GPT-5.5 | construction solver, not identified in what I read | 7 models including GPT-5.5 | Partly | 5 | None in Table 1 |
| [TASTE](https://arxiv.org/abs/2605.28556) | GPT-5.2 / Gemini-3 | validity verifier; no success-drop filter found | 6 models | Partly | 1 (3 on Airline) | States there are none |
| [TRACE](https://arxiv.org/abs/2510.00415) | Qwen3-Coder-480B | budgeted solver | DeepSeek-v3.1, Gemini-2.5-flash, KIMI-K2, GPT-5-Mini | Appears disjoint from generator | 1 on GAIA, 10 on AIME | None found |
| [EvoProbe](https://arxiv.org/abs/2610.19433) | 8 examiner models | DeepSeek-V4-Flash-Preview | the same 8 models | No | 3 | Not established |
| [TURTLE](https://arxiv.org/abs/2610.27307) | AlphaEvolve proposer | Gemma 4 31B-it | same solver | **No** | 10 | None found |
| [Harness RSI](https://arxiv.org/abs/2610.03548) | harness LLM | DeepSeek-V4-Pro | same solver on 50 held-out seeds | **No** (seeds disjoint, model not) | 4 | None found |
| [HARDEN](https://arxiv.org/abs/2609.30571) | Claude Opus 4.8 | Qwen3.5 at each scale | same model | **No** | 10 | 95% case bootstrap with model outputs held fixed |
| [CalibForge](https://arxiv.org/abs/2608.06352) | DeepSeek-V4-Pro | DeepSeek-V4-Flash, GLM-5, Kimi K2.5 | trained students, not task difficulty | Difficulty on other models not reported | apparently 1 per solver per probe | downstream only |
| [Envs-FORGE](https://arxiv.org/abs/2608.14312) | synthesis model | current policy, on the seed only | downstream training | No | not found | None found |
| [RTE](https://arxiv.org/abs/2612.10994) | GLM-5.2 | learner (Qwen3.5) and a fixed solver | downstream Terminal-Bench 2.1 | Difficulty on other models not reported | 2–6 | Not established |
| [AutoEnvScaling](https://arxiv.org/abs/2610.14163) | frontier models or self | current solver | downstream and solver pass rate | No | 4, extended to 8 | Wilson intervals on validity |
| [RIDE](https://arxiv.org/abs/2511.04120) | RIDE-8B | ranker fitted on 35 LLMs | 26 models | Overlap not checked | 1 | None found |

- BenchEvolver: "The decrease holds for every model in the evaluation suite, including models not used during evolution." Medium/Hard drops for outside models are GPT-5.5 −20.0/−34.8, Gemini-3.5-Flash −22.1/−37.3, DeepSeek-V4-Pro −38.6/−60.5 and Qwen-3.7-Max −30.7/−15.8. [2606.01286](https://arxiv.org/abs/2606.01286v2)
- MetaBench-Harness: "strictly separate the models used for benchmark generation from those used for evaluation". [2609.33411](https://arxiv.org/abs/2609.33411)
- HARDEN names the gap itself: "Cross-model transfer of difficulty remains to be measured." [2609.30571](https://arxiv.org/abs/2609.30571)
- TASTE states that it reports "point estimates" "without explicit error bars or confidence intervals" and "did not run additional seeds". [2605.28556](https://arxiv.org/abs/2605.28556)
- OpenTWBench [searched] measures the transfer bias of filtering, not evolution. Leave-one-out gaps are +20.7 for Mistral-Large, +5.1 for gemma-4-31B, and between −2.9 and 0.0 for the other four models I recorded. [2610.19848](https://arxiv.org/abs/2610.19848)

### Inferences
- Defensible wording: "several papers test on some outside models, but few keep generator, filter and evaluator fully separate, and I found none that combines this with a null-edit control."
- A disjoint evaluator and fresh runs remove selection bias from the average drop. They do not say how many individual accepted tasks are false positives.

### Gaps
- BenchEvolver v1 may differ from v2 on panel overlap; only v2 was read.
- AGNI's weak solver and construction solver, and RIDE's 35-versus-26 model overlap, were not resolved.

## How do existing works separate "hard" from "broken, ambiguous or unsolvable", and how many hard-looking tasks were invalid?

### Takeaway
Common tools are oracle solutions, empty-solution checks, LLM audits and human review. Among tasks that look hardest, reported invalid or unsupported shares run from about one third to 73%, so broken tasks look at least as serious as sampling noise.

### Cited Findings
- Terminal-Bench 3 audit [about 5 of 8 pages read]: of 125 tasks with no honest pass, arXiv v1 lists 78 certified unsolved, 14 broken oracle, 8 infrastructure, 4 exploit-only and 21 uncertified. Its 1,309 "nop" trials are empty *solutions*, not null edits. [2609.26826](https://arxiv.org/abs/2609.26826)
- Harbor-Index [searched]: "roughly one third of the hardest candidate tasks are rejected as broken rather than genuinely difficult". [2609.04298](https://arxiv.org/abs/2609.04298)
- Edit, But Verify [abstract-level passage read]: "Of the 15 EDIT-Bench problems no model solves, 11 (73%) trace to benchmark artifacts". [2604.05100](https://arxiv.org/abs/2604.05100)
- ABA audit [abstract and summary table read]: critical issues in "over 25.7% of the evaluated tasks" across 168 benchmarks. This covers all tasks, not only hard ones. [2605.26079](https://arxiv.org/abs/2605.26079)
- BenchEvolver post-hoc audits: 88.7–97.9% of accepted tasks pass for most configurations, and 69.7–73.7% for the AutoCode baseline. [2606.01286](https://arxiv.org/abs/2606.01286v2)
- AutoEnvScaling: valid-environment rates of 3.5–74.6% with plain prompting and 64.8–94.0% with its method. [2610.14163](https://arxiv.org/abs/2610.14163)
- RTE requires at least one pass from a fixed solver, so an accepted task has been solved at least once. [2612.10994](https://arxiv.org/abs/2612.10994)
- HARDEN: LLM checks discard 42.0% (FinQA), 3.5% (PubMedQA) and 23.0% (ContractNLI) of one-shot mutations. The authors say their human validation gives "limited evidence". [2609.30571](https://arxiv.org/abs/2609.30571)

### Inferences
- In the Terminal-Bench 3 arXiv v1 counts, 47 of 125 (37.6%) do not support a "genuinely hard" reading.
- A null edit does not detect broken tasks. An unsolvable edit passes any "accept if lower" rule, so a solvability check is needed as well.

### Gaps
- The NeurIPS page for the Terminal-Bench 3 audit gives different counts (79/14/8/1/23) from arXiv v1. I did not resolve this.
- OpenAI's figure of about 30% broken tasks in SWE-Bench Pro was seen only in a search summary.

## Is there work separating genuine from artificial difficulty with a control?

### Takeaway
Yes, outside task evolution. SUSTAINSCORE adds a constraint the model's own successful answer already meets, which is essentially a redundant-requirement arm, and includes a length-matched control. I found no such arm inside a task-evolution pipeline.

### Cited Findings
- Qi et al., Jan 2026 [abstract, method and §4.1 read] measure the "task performance drop after inserting into the instruction a self-evident constraint, which is naturally met by the original successful model output and extracted from it". Domains are math, multi-hop QA and code. [2601.22047](https://arxiv.org/abs/2601.22047)
- With a single constraint, average retained performance is 77.2 (Length), 77.4 (Keyword), 82.3 (Style), 84.1 (Method) and 85.0 (Structure). [2601.22047](https://arxiv.org/abs/2601.22047)
- Its length-matched paraphrase, on math only, retains 92.6–97.9, against 86.5–91.3 with constraints. [2601.22047](https://arxiv.org/abs/2601.22047)
- GSM-NoOp [relevant passages read] adds "seemingly relevant but ultimately inconsequential statements" and reports drops of "up to 65%". [2410.05229](https://arxiv.org/abs/2410.05229)
- Beyond Token Noise [relevant passages read] compares local edits with discourse-level rewrites. GPT-5 on ARC-C scores 97.00 at baseline, 96.02 with local edits and 92.26 with discourse rewrites. [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2602.pdf)
- Same Task, Different Statement [abstract read]: meaning-preserving rewriting is not neutral; "blind rewriting loses 5.6%". [2611.14997](https://arxiv.org/abs/2611.14997)
- Noise Floor Audit [abstract and introduction read]: at temperature 0, meaning-preserving prompt changes give paired standard deviations 11–58 times larger than plain re-runs. [2608.22331](https://arxiv.org/abs/2608.22331)
- Code2Math [searched; rubric read] separates "Artificial Complexity from Cognitive Depth" with an LLM rubric, not a behavioural control. [2603.03202](https://arxiv.org/abs/2603.03202)

### Inferences
- The proposal's Redundant arm needs to cite 2601.22047. The new part would be using it as a subtraction inside a task-evolution pipeline with agents.
- Two controls are needed: an unchanged re-run for sampling noise, and a redundant or paraphrased edit for the effect of touching the text. At temperature 0 the first alone would understate the noise.
- SUSTAINSCORE keeps only tasks solved once without the constraint, so part of its drop may itself be regression to the mean. Adding an unchanged re-run would improve on it.

### Gaps
- I found no unchanged-prompt re-run baseline in the parts of 2601.22047 that I read. The remaining appendix was not read.
- No redundant-text control was found for multi-step agent environments. I ran only a few searches aimed at this.

## What do statistics and psychometrics recommend that has been applied to LLM task selection?

### Takeaway
Item response theory is already used to choose or generate items, and sequential tests are used for prompt and pipeline changes. Inside task synthesis, the closest thing to sequential testing I found is AutoEnvScaling's extra rollouts near a band edge.

### Cited Findings
- RIDE trains its question rewriter with a ranker based on a Rasch model fitted on 35 LLMs; accuracy falls 21.73% on average over 26 models. [2511.04120](https://arxiv.org/abs/2511.04120)
- BenchFill [searched; calibration passages read] rewrites items toward a target difficulty with online IRT calibration and picks the candidate closest to the target. It compares against a budget-matched best-of-N baseline. [2610.29927](https://arxiv.org/abs/2610.29927)
- AutoEnvScaling runs 4 rollouts and extends to 8 when the mean is within 0.15 of a band edge, keeping means in [0.25, 0.75]. [2610.14163](https://arxiv.org/abs/2610.14163)
- PACE controls the false-commit probability per decision under optional stopping: "a per-decision guarantee, not a run-level one". [2606.08106](https://arxiv.org/abs/2606.08106)
- 2612.15967 shows the power cost of strict rules. At a 0.5σ effect, power is 0.672 for best-of-one, 0.180 for a five-run Welch test and 0.019 for the strictest e-process. [2612.15967](https://arxiv.org/abs/2612.15967)
- 2612.14233 advises reporting fresh-attempt accuracy and estimating the rule on your own pool: "Rules should not be transferred to a differently composed pool." [2612.14233](https://arxiv.org/abs/2612.14233)

### Inferences
- A calibrated threshold should come with its power, because strict rules reject many truly harder edits.
- The null pass rate depends on the pool's success-rate distribution, so it should be measured per environment and model.
- A test per candidate does not cover trying many candidates per task. The null arm should copy the full procedure, including the number of candidates and re-probes.

### Gaps
- For BenchFill I found no fresh re-estimate of the selected item's difficulty, so a winner's-curse risk may remain. This was a passage-level read.
- Not opened or not read: Agent Psychometrics (2604.00594), Efficient Benchmarking of AI Agents (2603.23749), Fluid Benchmarking (2509.11106), ATLAS (2511.04689), Miller on error bars (2411.00640), Andrews et al. on inference on winners, Efron on Tweedie's formula.
