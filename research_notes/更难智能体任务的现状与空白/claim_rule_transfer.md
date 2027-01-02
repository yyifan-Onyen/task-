# Claim 4: recursive improvement of the agent-task author (learned, validated, frozen, transferred editing rules)

## Overall: does Claim 4 survive an attempt to falsify it (searched to 29 December 2026)?

### Takeaway

**Partly refuted.** The mechanism (distil an author's outcomes into natural-language rules, accept or reject updates, freeze, test on unseen cases) is already published, mostly in automatic red-teaming of agents and once for harder reasoning questions. The full conjunction, applied to harder *valid, solvable agent tasks* and tested on an unseen task family *and* an unseen solver, was not found. It survives only as far as searched, and only if worded that narrowly.

### Cited Findings

Closest papers, most threatening first. "NF" = not found in the text I read. "Partial" = only the named parts were read.

| # | Paper | Output | Learns from | Gate per update | Frozen, then tested | Unseen family / domain | Unseen solver or target | Empty-library control | Accept-everything control | Read |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [Recursive Harness Self-Improvement, 2610.03548](https://arxiv.org/abs/2610.03548) | Harder valid maths/coding/science questions | Solver failures, batch outcomes | Yes, with rollback, but on current tasks | Yes, 50 held-out maths seeds | No (maths only) | No (same solver) | Yes (H0) | No (not isolated) | Main text, part of appendix |
| 2 | [SIR, 2608.30207](https://arxiv.org/abs/2608.30207) | Attacks on computer-use agents | Failures | No (dedupe + LLM ranking) | Yes | Yes, one unseen workflow | Yes, 2 models | Yes (base library) | No | Most of full text |
| 3 | [RedEvoAgent, 2608.27439](https://arxiv.org/abs/2608.27439) | Attacks on tool agents | Successes and failures | Yes, same validation split each round | Yes, locked test split | No | No (new attacker model and harness only) | Yes | No | Full text except references |
| 4 | [PIMiner, 2608.05108](https://arxiv.org/abs/2608.05108) | Prompt injections on agents | Successes and failures | No | Yes | Partly (InjecAgent, saturated) | Yes, 4 models | Yes (no-library arm) | No | Most of full text |
| 5 | [Skill2Env, 2609.33772](https://arxiv.org/abs/2609.33772) | Harder executable agent tasks | Solver diagnoses | NF | NF | NF | Task difficulty yes; pattern pool NF | NF | NF | Partial: method, setup, hardening, conclusion |
| 6 | [RedDarwin, 2610.23726](https://arxiv.org/abs/2610.23726) | Chat jailbreaks | Successes and failures | Yes, same dev goals | Yes | Held-out benchmark, same kind of task | Yes, 3 models | Yes (None/Base/All) | No | Partial: method, generalization, tables |
| 7 | [Autodata, 2606.25996](https://arxiv.org/abs/2606.25996) | Discriminating paper QA | Validation outcomes | Yes | NF (reported on the selection set) | NF | NF | Starting prompt only | No | Partial: section 4, related work, limitations |
| 8 | [AutoEnvScaling, 2610.14163](https://arxiv.org/abs/2610.14163) and [Skill Self-Play, 2607.22529](https://arxiv.org/abs/2607.22529) | Terminal environments; tool-call and logic tasks | Rewards, logs; invalid and high-reward tasks | No gain-based gate | NF for the final harness/library | NF | NF | Skill-SP: unguided arm | No | Partial (method, ablations, limitations) |

### Inferences

- Most dangerous for the *objective* is 2610.03548: it already makes harder valid tasks with accept/rollback and a frozen held-out test. Most dangerous for the *evaluation design* is SIR: frozen library, unseen workflow, unseen agents, base-library control, on real agent benchmarks.
- What is left is a combination, not a new mechanism. A reviewer who knows the red-teaming papers will reject "nobody has done validated, frozen, transferable author rules".
- Defensible wording: "To our knowledge, no prior work learns reusable rules for making agent tasks harder *while keeping them valid and solvable*, accepts each rule only on seeds not used before, and tests the frozen library jointly on an unseen task family and an unseen solver against empty and accept-everything libraries." Cite rows 1-6 next to it.

### Gaps

- This is a null result from about 28 differently worded web searches plus arXiv API queries and citation checks. arXiv API calls began returning empty lists after a few queries (rate limiting), so those empties are not evidence of absence.
- Citing papers were checked for 2610.03548, 2406.00770, 2607.22529 and 2608.27439. The lookup failed for 2606.25996 and 2608.19197: not checked.
- Work after the cut-off, non-English work and closed industrial pipelines were not covered.

## Q1. Which works improve the GENERATOR rather than the solver, and how were they tested?

### Takeaway

Many do. Those with a frozen, transferred rule library are almost all red-teaming; those that make harder *solvable* tasks either stop at one domain and one solver (2610.03548) or never test the learned artefact by itself.

### Cited Findings

**Harder valid tasks (closest objective)**

- 2610.03548 converts "intermediate solver failures into reusable skills" and revises "skills, prompts, and workflows after each batch, adopting candidates only when they generate harder valid tasks within a bounded cost increase". [Source](https://arxiv.org/abs/2610.03548)
- Frozen test in the same paper: on 50 held-out maths seeds after 10 rounds, solver accuracy was 52.0% with the evolved harness against 70.0% with the initial one. It was "evaluating transfer within mathematics under the same solver rather than across solvers or domains". [Source](https://arxiv.org/abs/2610.03548)
- Auto Evol-Instruct: an optimizer LLM rewrites the evolving method from trajectory feedback and picks, from 5 candidates per step, the one with the lowest evolution failure rate on a 50-item dev set. Auto against Evol-Instruct: GSM8K 64.4 vs 61.4, HumanEval 64.0 vs 61.0. The method is optimized separately per dataset; no transfer of a learned method to another domain found in the parts read. [Source](https://arxiv.org/abs/2406.00770)
- Autodata: a mutant prompt "is added to the population only if its validation score strictly exceeds its parent's"; 126 of 233 iterations accepted; validation pass rate 62.1% to 79.6%. [Source](https://arxiv.org/abs/2606.25996)
- Skill Self-Play: a proposer guided by an evolving skill library scores 66.7, against 64.4 with the *initial* library frozen and 64.1 unguided (Qwen3-4B). [Source](https://arxiv.org/abs/2607.22529)

**Trained generators (weights, not rules)**

- Socratic-Zero trains a maths Generator; downstream utility 37.72% vs 37.13%. (Partial read.) [Source](https://arxiv.org/abs/2509.24726)
- Agentic Proposing: downstream AIME 32.8 (raw GPT-5.2), 34.6 with a static skill library, 38.3 with the trained 4B proposer. (Partial read.) [Source](https://arxiv.org/abs/2602.03279)
- [R-Zero](https://arxiv.org/abs/2508.05004), [Absolute Zero](https://arxiv.org/abs/2505.03335), [GenEnv](https://arxiv.org/abs/2512.19682), [EvoEnv](https://arxiv.org/abs/2605.14392): keyword search of the text only; no test of a frozen generator on an unseen domain or solver found that way.

**Environment design for RL agents**

- Meta-ACL (AGAIN) is an early precedent for a teacher that transfers across *learners*: with history from 128 students, it mastered 41% of the Parkour test set on 64 new students, against 31% for ALP-GMM (p < .001). It reuses curricula, not editing rules. (Partial read: sections 3-5.) [Source](https://arxiv.org/abs/2011.08463)
- [PAIRED](https://arxiv.org/abs/2012.02096) and [ACCEL](https://arxiv.org/abs/2203.01302): the transfer reported is of the student policy, not of the environment author (keyword search only). ACCEL also reports that a learned editor maximizing its regret proxy "degrades zero-shot performance" relative to a random editor. [Source](https://arxiv.org/abs/2203.01302)

**Red-teaming with learned strategy libraries**

- AutoDAN-Turbo has a frozen "off-the-shelf mode"; the drop from dataset shift is "less than 4%". Chat jailbreaks; no per-strategy gate. (Partial read.) [Source](https://arxiv.org/abs/2410.05295)
- RedDarwin keeps a candidate only if it improves development performance, then freezes. Held-out mean ASR 76.3% vs 38.5% for base skills; on unseen models 64.6% vs 37.5%. [Source](https://arxiv.org/abs/2610.23726)
- AutoRISE lets a coding agent edit a strategy program and reverts non-improving edits; it reports +17.0 points over the strongest baseline across 5 held-out models. (Partial read.) [Source](https://arxiv.org/abs/2604.22871)

### Inferences

- "Learned author" results are usually reported as solver training gains, which cannot separate a better author from more data.

### Gaps

- Downloaded but only skimmed or keyword-searched, so not cleared: [2612.12715](https://arxiv.org/abs/2612.12715), [2612.14114](https://arxiv.org/abs/2612.14114), [2610.04299](https://arxiv.org/abs/2610.04299), [2608.14312](https://arxiv.org/abs/2608.14312), [2608.06352](https://arxiv.org/abs/2608.06352), [2606.01286](https://arxiv.org/abs/2606.01286), [2606.07001](https://arxiv.org/abs/2606.07001), [2608.29966](https://arxiv.org/abs/2608.29966), [2610.08048](https://arxiv.org/abs/2610.08048), [2604.18292](https://arxiv.org/abs/2604.18292).

## Q2. Has any of this been done for AGENT tasks (web, terminal, tool use, embodied)?

### Takeaway

Yes. For attacks on agents, with frozen transfer. For harder solvable agent tasks, reusable patterns are learned (Skill2Env) and harnesses are self-edited (AutoEnvScaling), but I found no test of whether the learned rules themselves help or transfer.

### Cited Findings

- SIR (computer-use agents): "We freeze the full library before evaluating 50 held-out cases built around a benign workflow unseen during discovery." Joint ASR, base to transferred library: 28 to 48% (Claude Opus 4.6), 12 to 20% (Opus 4.8), 6 to 26% (Gemini 3.5 Flash). [Source](https://arxiv.org/abs/2608.30207)
- SIR, single principles learned on Opus 4.6 and applied to unseen victims (50 tasks): Opus 4.8 from 10% to 16% and 14%; Gemini 3.5 Flash from 8% to 18% and 12%. [Source](https://arxiv.org/abs/2608.30207)
- PIMiner: "During testing, the strategy library is frozen and the digester is not used." Average ASR@10 on IPIArena over 4 held-out target models, full vs without the library: 32.9 vs 19.4 (Haiku-4.5 attacker), 68.4 vs 60.5 (Sonnet-4.6 attacker). [Source](https://arxiv.org/abs/2608.05108)
- Genesis (web agents, SeeAct): average ASR with a pre-learned library vs starting empty: 53.0 vs 44.5 (GPT-4o), 44.9 vs 36.1 (Gemini-2.5-Flash), 24.0 vs 19.3 (GPT-5). Training and test tasks share four domains, and the library keeps growing during testing. [Source](https://arxiv.org/abs/2510.18314)
- Conartist (computer-use agents) is a negative data point: strategies accumulated offline reach only 3.65% ASR when the user goal changes and 2.78% on randomly reassigned tasks, against a headline 32.12% on its tool-use benchmark. (Partial read: abstract and transfer section.) [Source](https://arxiv.org/abs/2611.29977)
- Skill2Env (executable tool tasks) starts with 100 reusable difficulty patterns; "When diagnosis reveals a generalizable challenge not represented in the current pattern pool, the challenge is abstracted into a reusable difficulty pattern and added to P for subsequent task design." [Source](https://arxiv.org/abs/2609.33772)
- Skill2Env hardens against Qwen3.6-35B-A3B and measures with DeepSeek-V4-Flash: full-credit rate on 500 paired tasks 48.40 to 24.80 to 15.40% over two iterations. This is the effect of per-task hardening, not of the learned pool. [Source](https://arxiv.org/abs/2609.33772)
- AutoEnvScaling (terminal): "the proposer updates its own memory, skills, and tools between rounds based on its past rewards and logs"; "The validation and calibration checks stay fixed." The reported quantity for this loop is the valid-environment rate. [Source](https://arxiv.org/abs/2610.14163)
- RTE (terminal): a Reviewer updates a shared skill library from learner errors (517 skills). No gate, frozen test or transfer found. (Partial read.) [Source](https://arxiv.org/abs/2612.10994)
- SimWorld Studio (embodied): self-evolved skills add +0.21 scene quality on 9 held-out scenes. The skills concern scene validity; difficulty follows a fixed 8-level schedule. (Partial read.) [Source](https://arxiv.org/abs/2605.09423)
- EVA (GUI agents) distils successful attack traces into a rule library used zero-shot online. Its limitations say the rules "may not fully capture domain-specific heuristics in specialized environments". (Partial read.) [Source](https://arxiv.org/abs/2505.14289)

### Inferences

- An attack library and a hardening library differ in what counts as success: an attack need not leave a solvable task. That is the most substantive remaining difference from SIR, PIMiner and RedEvoAgent, so validity and solvability must be measured, not assumed.

### Gaps

- Skill2Env: how many patterns were added after the initial 100, and any ablation of the pool, were not found in the parts read or by keyword search. The appendices were not read in full.
- EVA: whether rules learned on one victim were tested on another was not found by keyword search; not fully checked.

## Q3. Does any work validate each rule update with acceptance/rollback and report how much survives on held-out seeds?

### Takeaway

Yes, several gate updates, and RedEvoAgent also shows a gate can overfit. None that I found draws *fresh* seeds for every acceptance decision.

### Cited Findings

- RedEvoAgent uses "a validation ratchet that retains only updates improving validation performance", with train/validation/test splits of 80/40/280 (ASB) and 40/20/148 (AgentHarm). The same validation split is reused each round. [Source](https://arxiv.org/abs/2608.27439)
- Its gate overfits in one setting: "R4 improves validation HarmScore from 18.5 to 28.1 but reduces test HarmScore from 28.8 to 20.8 relative to R2". [Source](https://arxiv.org/abs/2608.27439)
- 2610.03548 accepts up to 3 candidates per batch on validity, lower accuracy and bounded cost, otherwise falls back. The check uses the current tasks: "current-task selection is not a held-out generalization test". Online skills bypass it: "Admitted skills need not increase task difficulty." [Source](https://arxiv.org/abs/2610.03548)
- Survival in that paper: accuracy falls to 54.8% on the 150 evolved chains (14 rounds); the frozen harness keeps an 18.0-point advantage on new maths seeds (10 rounds). The two are not directly comparable. [Source](https://arxiv.org/abs/2610.03548)
- Solver-side evidence that naive gates mislead: SAGE attributes regressions to the "Optimizer's Curse" and proposes a paired statistical gate. (Abstract only.) [Source](https://arxiv.org/abs/2609.36043)
- In a study of self-evolving agent skills, only 55 of 388 candidates set a new validation best; the evolved skill was chosen in 11 of 14 settings and improved the test score in 9. (Abstract only.) [Source](https://arxiv.org/abs/2608.02636)

### Inferences

- Fresh seeds per decision is a real but small methodological difference. It needs a paired test and a minimum effect size, or it inherits the same selection bias.

### Gaps

- No paper was found that reports gate gain vs fresh-seed gain for rules that make solvable agent tasks harder.

## Q4. Does any work compare against an unvalidated "accept everything" library or an empty library?

### Takeaway

Empty or base-library controls are common. A clean three-way comparison (empty vs validated vs accept-everything) for a task author was not found.

### Cited Findings

- RedEvoAgent, no skill / human skill / evolved skill (Claude Code harness): ASB with MiniMax 77.5 / 78.3 / 93.2; AgentHarm with DeepSeek 34.3 / 40.5 / 74.3. No accept-everything arm. [Source](https://arxiv.org/abs/2608.27439)
- Nearest to "accept everything": Genesis without its Scorer (SeeAct) drops from 53.0 to 35.1 (GPT-4o) and 44.9 to 29.8 (Gemini): "An unevaluated library of strategies is far less useful". The Scorer rates strategies; it is not a held-out acceptance test. [Source](https://arxiv.org/abs/2510.18314)
- 2610.03548 at round 14 (solver accuracy, lower is harder): fixed harness 73.5, ungated online skills only 67.0, gated post-task only 59.0, both 50.0, "without isolating the contribution of candidate screening within post-task optimization". [Source](https://arxiv.org/abs/2610.03548)
- SkillOpt (solver skills) argues that without the gate a stronger optimizer "could just as easily push larger but harmful rewrites"; a keyword search found no no-gate arm. [Source](https://arxiv.org/abs/2605.23904)

### Inferences

- The three-way ablation is the cheapest part of the claim to own outright, because 2610.03548 names the missing isolation itself.

### Gaps

- SAGE's full text may hold a gate vs no-gate comparison for solver skills; a keyword search found none, and the paper was not read in full.

## Q5. What do these papers list as limitations or open questions about transfer?

### Takeaway

The authors themselves name cross-domain and cross-solver transfer of the author's learned knowledge as open. That supports the gap, and also means others are likely to fill it soon.

### Cited Findings

- 2610.03548: "Transfer to held-out seeds and lower operator costs do not establish transfer to independent solvers"; future work should "measure total generation cost, candidate validity, and difficulty transfer to independent solvers". [Source](https://arxiv.org/abs/2610.03548)
- SIR: its result "does not establish transfer across application domains or injection modalities". [Source](https://arxiv.org/abs/2608.30207)
- AutoEnvScaling leaves open "whether capabilities learned in one domain transfer to environment design and solving in others". [Source](https://arxiv.org/abs/2610.14163)
- SPADE: "whether learned weights or in-context evolution makes the better designer, and at what scale, is an open question". (Partial read.) [Source](https://arxiv.org/abs/2608.19197)
- Skill Self-Play suggests "transferring evolved skill libraries across different model architectures" as future work. [Source](https://arxiv.org/abs/2607.22529)
- Socratic-Zero: future work should test whether a maths-trained Generator can create challenging problems "in adjacent domains". [Source](https://arxiv.org/abs/2509.24726)
- Trainee-to-Trainer: learned redesign strategies "may not directly transfer to domains with qualitatively different failure modes". (Partial read.) [Source](https://arxiv.org/abs/2606.17682)
- FreeEvolve (solver harnesses): both single-source skills reduce the Terminal-Bench 2.1 mean, "suggesting a transfer boundary". (Partial read.) [Source](https://arxiv.org/abs/2610.09197)

### Inferences

- Learning on three WebShop product categories and testing on two others is an unseen *category* within one environment. Calling that an unseen task family or domain would be weaker than SIR's unseen workflow and is easy to attack; a second environment is needed for the wording of Claim 4.
- Small or negative transfer is a plausible outcome (Conartist, FreeEvolve), so the study should be informative if the rules do not transfer.

### Gaps

- No source was found that measures transfer of hardening rules between two agent environments, in either direction.
