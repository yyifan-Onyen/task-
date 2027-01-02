# Automatically making harder, still-solvable tasks for LLM agents: state of the field at 29 December 2026

Evidence labels used on every claim:
- **[FT]** = I read the relevant passage in the paper's own extracted full text.
- **[ABS]** = I read only the abstract (from the paper's PDF).
- **[SNIP]** = search snippet or automatic summary only. Verify before citing.

About 130 PDFs were downloaded and keyword-searched. Only the passages marked [FT] were actually read. "Not found" means not found in that set plus the searches listed under Gaps. It is not proof of absence.

## 1. What are the main families of methods, and who is strongest in each?

### Takeaway
The general idea ("take a task, make it harder, check it is still solvable") is **not** a blank area. It is crowded, and most of the strongest 2026 work targets terminal and coding agents. The newest work (Aug-Dec 2026) already reads the solver's trajectories to decide the edit, and does so online during training.

### Cited Findings

**A. Edit the instruction**
- AgentGen (KDD 2025) evolves planning tasks in both directions, easier and harder ("Bi-Evol"), over 592 generated environments with 20 tasks each. ALFWorld is only an out-of-domain test there. [FT] — [2408.00764](https://arxiv.org/abs/2408.00764)
- RLAnything (Feb 2026) rewrites the ALFWorld goal (object type, receptacle type) to be harder or easier. [FT] — [2602.02488](https://arxiv.org/abs/2602.02488)
- ProgSearch (Salesforce, 2025) keeps adding facts to a web question until a frontier baseline web agent fails. [SNIP] — [2510.13913](https://arxiv.org/abs/2510.13913)

**B. Edit or extend the reference solution first, then derive the task**
- BenchEvolver (Jun 2026), coding. [FT] — [2606.01286](https://arxiv.org/abs/2606.01286)
- RST, Recursive Synthetic Terminal Tasks (Tencent, Aug 2026): 37,484 tasks from 639 seeds over 15 rounds. [FT] — [2608.05466](https://arxiv.org/abs/2608.05466)
- DeeperSWE / SWE-Carve (Dec 2026): deletes supporting functions around a passing patch, with no LLM in the construction step. [FT] — [2612.30583](https://arxiv.org/abs/2612.30583)

**C. Edit the environment, keep the goal and the grader**
- AGNI (Sep 2026), terminal. [FT] — [2609.33870](https://arxiv.org/abs/2609.33870)
- EnvHarness (Google, Aug 2026): plug-in layer that changes the start state, the actions/observations, or chains environments. Covers ALFWorld, WebArena, WebShop, SWE-bench Verified, OfficeQA, SpreadsheetBench. [FT] — [2608.19880](https://arxiv.org/abs/2608.19880)
- TASTE (May 2026): keeps the tool-call sequence, adds confusable records. [FT] — [2605.28556](https://arxiv.org/abs/2605.28556)
- ProEvolve (Mar 2026): graph-based evolution of tools, schemas and data in e-commerce and airline domains. [ABS] — [2603.05910](https://arxiv.org/abs/2603.05910)

**D. Compose sub-tasks**
- AgentSynth (ICLR 2026): over 6,000 computer-use tasks; success falls from 18% at level 1 to 4% at level 6; $0.60 per trajectory. [ABS] — [2506.14205](https://arxiv.org/abs/2506.14205)
- GEvol (18 Dec 2026): picks combinations of edits that share resources and operations in a task graph. [FT] — [2612.29820](https://arxiv.org/abs/2612.29820)
- Depth (Nov 2026): builds a terminal task segment by segment, each from the state the last one left. [FT] — [2611.01927](https://arxiv.org/abs/2611.01927)

**E. Generate from tool or skill graphs**
- Agent-World (Apr 2026): tool-graph and programmatic synthesis plus a self-evolving arena. [ABS] — [2604.18292](https://arxiv.org/abs/2604.18292)
- Firefly (May 2026): explores real APIs first, then writes the task backward; 5,144 verified tasks, 240 servers, 993 tools. [ABS] — [2605.17558](https://arxiv.org/abs/2605.17558)
- SkillSynth (Apr 2026): samples paths from a skill graph. [ABS] — [2604.25727](https://arxiv.org/abs/2604.25727)
- CrossEnv (Nov 2026): links tasks across environments with an entity-tool graph. [ABS] — [2611.22777](https://arxiv.org/abs/2611.22777)

**F. Learn from solver feedback (closest to this project)**
- ArtRL (UC Berkeley / Meta / Princeton, 14 Dec 2026): a coding agent reads the policy's traces and rewrites each stalled training task online. [FT] — [2612.21970](https://arxiv.org/abs/2612.21970)
- AutoEnvScaling (Microsoft and others, Oct 2026). [FT] — [2610.14163](https://arxiv.org/abs/2610.14163)
- CalibForge (Aug 2026). [FT] — [2608.06352](https://arxiv.org/abs/2608.06352)
- Recursive Task Evolution, RTE (Dec 2026). [FT] — [2612.10994](https://arxiv.org/abs/2612.10994)
- TURTLE (Oct 2026). [FT, partial] — [2610.27307](https://arxiv.org/abs/2610.27307)
- EvoProbe (Oct 2026): 8 models, 66 cybersecurity tasks; all 8 score lower after one update (mean Outcome -11.8%, mean Pass^3 -40.0%, relative). [ABS] — [2610.19433](https://arxiv.org/abs/2610.19433)
- CUA-SEE (Nov 2026): the same loop for computer-use agents, co-evolving tasks and verifiers from rollouts. [ABS] — [2611.30962](https://arxiv.org/abs/2611.30962)

**G. Co-evolve solver and generator**
- RIPPLE (18 Dec 2026): one base model plays proposer, solver and judge; ALFWorld, ScienceWorld, WebShop, multi-hop search. [FT] — [2612.31742](https://arxiv.org/abs/2612.31742)
- Explorer-Zero (Oct 2026): ALFWorld, ScienceWorld, AppWorld. [FT] — [2610.19868](https://arxiv.org/abs/2610.19868)
- GenEnv (Dec 2025): an LLM simulates the environment and is rewarded when success is near a target rate. [FT, partial] — [2512.19682](https://arxiv.org/abs/2512.19682)
- Tool-R0 (Feb 2026): 92.5% relative improvement over the base model from zero data. [ABS] — [2602.21320](https://arxiv.org/abs/2602.21320)
- SWE-Growth (Nov 2026): SWE-bench Pro 27.7 to 31.7, Terminal-Bench 2.1 11.0 to 17.2, from 101 seed issues. [ABS] — [2611.23876](https://arxiv.org/abs/2611.23876)
- EvoMCP (Oct 2026): gains of 16.5, 10.2 and 12.6 points on Toolathlon, MCPMark and MCP-Atlas. [ABS] — [2610.41479](https://arxiv.org/abs/2610.41479)

**H. Deliberately ignore the solver**
- Environment Evolution (Tencent, Sep 2026) raises difficulty without rolling out the target model and argues that model-specific failures are "weakness", not difficulty. [FT] — [2609.04128](https://arxiv.org/abs/2609.04128)

### Inferences
- Papers the existing notes (`.agent/survey.md`, `docs/proposal.md`) do not mention and that matter most: **ArtRL, RIPPLE, EnvHarness, RLAnything, GEvol, Depth, DeeperSWE, Environment Evolution, Explorer-Zero, CuES**.

### Gaps
- Semantic Scholar returned HTTP 429 for AGNI's citation list on one attempt and 0 citations on others, so AGNI's follow-up work may be missed. EnvHarness's citation list was never retrieved.
- One OpenReview search for ICLR 2027 returned no submission pages. Under-review work is therefore poorly covered.

## 2. For each important paper: seed, evidence, change, solvability check, difficulty measure, result

### Takeaway
Solvability is almost always shown by "a reference solution passes and an empty one fails". Difficulty is almost always the pass rate of a few rollouts (1 to 12). The best-controlled comparisons are ArtRL (traces masked), GEvol (graph vs text vs random edits) and DeeperSWE (the same warning added to both versions).

### Cited Findings

| Paper | Seed | Evidence that decides the edit | What changes | Solvability check | Difficulty measure | Headline result |
|---|---|---|---|---|---|---|
| [ArtRL](https://arxiv.org/abs/2612.21970) [FT] | 1,235 screened terminal tasks | Policy's traces + revision history + results on peer tasks, when a group of 12 is all-pass or all-fail | Anything: instruction, environment, solution, verifier; harder or easier | Reference passes a verifier written by a second agent that never saw it | 1-11 of 12 pass; fixed solver's output tokens | TB 2.1: 9B 22.2 to 40.2 (fixed tasks: 31.0); 35B 31.7 to 46.1; 122B 42.9 to 56.0 |
| [AutoEnvScaling](https://arxiv.org/abs/2610.14163) [FT] | Built by a proposer agent | Rollouts of the solver being trained | New environments each round | Reference passes, do-nothing fails | Solver pass rate | 35B on TB 2.1: 38.9-39.3 vs 34.6-35.5 for a static pool |
| [GEvol](https://arxiv.org/abs/2612.29820) [FT] | Terminal-Bench 1.0 / 2.1 | Task dependency graph, then feedback from one agent's attempt | Adds linked requirements, keeps original goal and verifier | A separate constructor produces a solution passing old and new checks | Success drop on 5 agents | TB 2.1: Haiku 5.5 70.0 to 34.5, GLM 52.8 to 20.6; 76 of 89 seeds evolved |
| [DeeperSWE](https://arxiv.org/abs/2612.30583) [FT] | Existing SWE tasks | Call graph + tests, no LLM | Removes supporting code; issue text and tests unchanged | The known patch restores everything | Paired Pass@1, 5 models | -17.2 to -32.8 points on 64 tasks; 4,504 seeds become 20,433 RL instances |
| [Environment Evolution](https://arxiv.org/abs/2609.04128) [FT] | 500 filtered environments (127 kept from 47,678 public ones, rest synthesised) | Planned solution sequence, no target rollouts | Scenario, skill or length, 15 generations | Oracle passes, no-op fails, rubric review | Pass rate over 8 rollouts, 3 models | 27B and 35B gain 14.4 and 18.0 points on TB 2.1 |
| [EnvHarness](https://arxiv.org/abs/2608.19880) [FT] | Any existing benchmark | Policy's success and failure traces, turned into a written diagnosis | Start state, actions, observations; goal and scorer unchanged | Fresh rollouts; success of 0 is treated as "unsolvable" and rejected | Success rate or step count | ALFWorld +5.9 average, +9.0 on unseen types vs original environments |
| [BenchEvolver](https://arxiv.org/abs/2606.01286) [FT] | LiveCodeBench, SciCode | Reference solution + memory of accepted edits | Solution first, then problem and tests | Execution of the evolved solution | Pass@1 on a model panel, re-measured afterwards with k = 8 | Medium 96.5 to 69.6, Hard 87.0 to 45.7 over 8 models |
| [TRACE](https://arxiv.org/abs/2510.00415) [FT] | GAIA, AIME-2024 | Agent explores around the seed task | New question and answer | Trajectory is replayed and checked | Pass@1, token length | GAIA round 2: DeepSeek-V3.1 41.8 to 18.8, GPT-5-mini 45.5 to 17.4 |
| [RST](https://arxiv.org/abs/2608.05466) [FT] | 639 verified terminal tasks | Parent's files, tools and dependencies; no learner signal | Extends the reference solution | Fresh sandbox run | Pass rate by round | DeepSeek-V4-Pro 72% at seed to 4% at round 15; about $0.05 per task |
| [RTE](https://arxiv.org/abs/2612.10994) [FT] | Small terminal pool | Learner's attempts, successful ones included | Adds a missing skill, or starts from a state the learner reached | Tests written from public instructions only | Not a drop; training gain | 27B on TB 2.1: 42.70 to 62.64 with 5.8k trajectories |
| [CalibForge](https://arxiv.org/abs/2608.06352) [FT] | Source clues | Outcomes and traces of strong and weak solvers | Whole terminal task | Execution + strong solver passes | Strong passes, weak fails | 30B: 17.60 with no solver, 23.97 single, 29.21 multi, 30.71 contrastive |
| [TURTLE](https://arxiv.org/abs/2610.27307) [FT, partial] | AppWorld, tau-Bench, AutomationBench | Solver completion rate + summary of its traces | Tool-use tasks | Solver sometimes succeeds | Target 50% completion | Share of hard tasks on AppWorld 20% to 53% (+165%) |
| [TASTE](https://arxiv.org/abs/2605.28556) [FT, partial] | tau2-Bench tools | Sampled tool sequences | Confusable records and user scenario; same gold tool calls | Agent given a hint must solve it | Pass rate, 11 model pairs | Gemini-3-Flash 0.82-0.94 to 0.28-0.61; evolved vs base versions of the same task: -28.6% to -40.5% relative |
| [AGNI](https://arxiv.org/abs/2609.33870) [FT, partial] | Three terminal benchmarks | Assumptions extracted from successful traces | Environment only | Adapted reference solution passes | Paired gap | Average pass@1 84.1 to 53.4, 63.6 to 37.6, 56.2 to 39.8; telling the solver about the change recovers 71.7% of the gap |
| [Envs-FORGE](https://arxiv.org/abs/2608.14312) [ABS] | Terminal seeds | Seed pass rate | One of six rewrite actions chosen by an optimiser | Gold solution verified | Pass rate near target | 35B: 40.0 to 49.2 on tb-core, 100 environments exported |

(TB = Terminal-Bench. Numbers are percentages unless stated.)

**Does looking at the solver's trajectory help? This has been tested, contrary to the existing proposal.**
- **ArtRL masks all traces and the memory built from them, leaving the task author only the pass counts.** Terminal-Bench 2.1 ends at 32.6 instead of 40.2. With traces, rewrites land on target 9 points more often on the first rewrite and 16 points more on the fourth or later. [FT §5.5] — [2612.21970](https://arxiv.org/abs/2612.21970)
- ArtRL's offline test: share of rewrites that are on target *and* judged valid goes 43.2% (base) to 52.7% (+ trace guidance) to 58.3% (+ memory) to 75.8% (+ separate verifier author). [FT §5.5, App. F] — [2612.21970](https://arxiv.org/abs/2612.21970)
- AutoEnvScaling removes past solver trajectories: the 35B score drops 3.6 points (GPT-5.6-sol as proposer) and 6.7 points (Claude Opus 5). [FT Table 3] — [2610.14163](https://arxiv.org/abs/2610.14163)
- GEvol, 30 tasks: a second authoring round *without* execution feedback gives 46.67 / 56.67% agent success, against 36.67 / 43.33% *with* it. The no-feedback round is also worse than stopping after round one (42.22 / 50.00%). [FT Table 4] — [2612.29820](https://arxiv.org/abs/2612.29820)
- CalibForge has a "No Solver" arm, so it does test feedback as a whole (17.60 to 23.97). Its single-solver arm shows outcome and trajectory together, so it cannot separate them. [FT Table 3] — [2608.06352](https://arxiv.org/abs/2608.06352)
- **Contradicting result:** Environment Evolution, which never looks at the target model, peaks at 71.5 / 64.9 on Terminal-Bench 2.1 against 62.9 / 55.1 for a co-evolution baseline built from failed trajectories. [FT §5.5] — [2609.04128](https://arxiv.org/abs/2609.04128)

**Random-choice controls exist too.**
- GEvol picks from the *same* list of legal edits by graph, by text only, or at random. Success drops: Haiku 33.3 / 21.3 / 18.7, Luna 15.7 / 12.4 / 6.4. On the 37 tasks all three methods evolved, the order is unchanged but the gap is smaller. [FT §5.3] — [2612.29820](https://arxiv.org/abs/2612.29820)

### Inferences
- The proposal's sentence that no paper separately tests whether seeing trajectories helps should be withdrawn. It was scoped to 10 papers, and even inside those 10 the CalibForge row ("only compared which solvers") is wrong.
- What still looks untested: (1) trace vs outcome for *making harder only* (ArtRL mixes harder and easier rewrites and masks traces and memory together); (2) which *location* in a successful trajectory to edit, against a random location in the same trajectory; (3) either question outside terminal tasks.

### Gaps
- For TURTLE, TASTE and AGNI I read only selected passages. Their ablations may contain more than is listed here.

## 3. How far does it go now: domains, scale, size of drops, training value, and what is solved or open?

### Takeaway
Making tasks harder and using them to train better agents both work, at a scale of tens of thousands of tasks and with drops of 10 to 40 points. What is **not** settled is whether the measured difficulty is real (selection noise, defects), what it is made of (length vs real decisions), and whether it holds outside terminal and code.

### Cited Findings

**Domains with at least one working system**
- Terminal: most of section 2. Code: BenchEvolver, DeeperSWE, SWE-Growth. Tool use: TASTE, TURTLE, EvoMCP. Computer use: CUA-Gym, AgentSynth, CUA-SEE. Search: Search-RSI, ProgSearch. Embodied text and shopping: section 6. Maths: Code2Math. [see entries] — [2605.25624](https://arxiv.org/abs/2605.25624), [2611.27780](https://arxiv.org/abs/2611.27780), [2603.03202](https://arxiv.org/abs/2603.03202)

**Scale**
- 37,484 terminal tasks (RST) [FT] — [2608.05466](https://arxiv.org/abs/2608.05466); 20,433 SWE instances [FT] — [2612.30583](https://arxiv.org/abs/2612.30583); 52,361 tool tasks in 5,018 environments (AgentOmnia, Huawei Cloud) [ABS] — [2607.23124](https://arxiv.org/abs/2607.23124)
- ArtRL gets its result from only 1,235 seeds, against 26.5 for Tmax-9B trained on 15K tasks. [FT] — [2612.21970](https://arxiv.org/abs/2612.21970)

**Training value has been shown repeatedly**
- See ArtRL, AutoEnvScaling, Environment Evolution, RTE, CalibForge in section 2.
- BenchEvolver: on held-out Hard problems, training on seeds only peaks at 45.1, evolved only 47.6, both 48.7. [FT] — [2606.01286](https://arxiv.org/abs/2606.01286)
- DeeperSWE did *not* run end-to-end RL; it only shows that trainable instances (mixed outcomes) rise from 108 to 218 across 363 sampled seeds. [FT, Limitations] — [2612.30583](https://arxiv.org/abs/2612.30583)

**Drops on models not involved in construction have been shown**
- BenchEvolver's drop holds for all 8 evaluated models "including models not used during evolution". [FT] — [2606.01286](https://arxiv.org/abs/2606.01286)
- AGNI builds its changes from GPT-5.5 trajectories only, then tests whether they matter to other models: 90.7 to 99.0% of other models' attempts touch the changed component, and at most 2.7% succeed by bypassing it. So trajectory-derived edits *do* transfer across models there. [FT Q5.1] — [2609.33870](https://arxiv.org/abs/2609.33870)
- DeeperSWE (5 models, LLM-free construction) and Environment Evolution (3 models, no target rollouts) give similar evidence. [FT] — [2612.30583](https://arxiv.org/abs/2612.30583), [2609.04128](https://arxiv.org/abs/2609.04128)

**Problem 1: is the difficulty real, or chance?**
- **ArtRL reports how often *unedited* tasks change by themselves.** In its fixed-task run, 24.4% of all-pass groups and 19.2% of all-fail groups become mixed when the same task is drawn one epoch later. The policy also trains in between, so this is not pure noise. [FT App. E] — [2612.21970](https://arxiv.org/abs/2612.21970)
- Search-RSI re-tests 2,000 candidates with 32 rollouts instead of 4: 4.8% of those discarded as "mastered" were really below 50%, and 12.6% of those routed as "beyond reach" were at least 25%. [FT App. D.11] — [2611.27780](https://arxiv.org/abs/2611.27780)
- CalibForge lists as a limitation that it uses one attempt per solver per round, so the pass/fail pattern "may vary across repeated attempts". [FT] — [2608.06352](https://arxiv.org/abs/2608.06352)
- RLAnything accepts a "harder" task when its accuracy is below the original's and above a floor, using 8 rollouts. I saw no noise correction. [FT] — [2602.02488](https://arxiv.org/abs/2602.02488)
- The Winner's Curse paper measures this for *prompt* selection, not tasks: 13 to 20 points of overstatement with 16 selection items. [ABS] — [2610.09239](https://arxiv.org/abs/2610.09239)
- Of 125 Terminal-Bench 3 tasks nobody passed, only 78 survive a validity screen. [ABS] — [2609.26826](https://arxiv.org/abs/2609.26826)

**Problem 2: what is the difficulty made of?**
- **Depth paper:** 94% of solved synthetic terminal tasks pass within three turns. "Synthesis has mostly added work, not depth." Turn count mostly reflects model habits and does not predict pass rate once depth is known (+0.06, 95% CI -0.18 to +0.26). Difficulty labels given at generation correlate with pass rate at only -0.07 to -0.11. [FT] — [2611.01927](https://arxiv.org/abs/2611.01927)
- GEvol keeps the added requirements but cuts their link to the original goal: success rises from 36.67 to 51.11 and from 43.33 to 66.67. So the link, not the extra text, carries much of the difficulty. [FT] — [2612.29820](https://arxiv.org/abs/2612.29820)
- **DeeperSWE adds the same one-line warning to both versions.** On 30 SWE-bench Verified tasks this nearly removes the gap for GPT-6.2-Sol (-3.3 points left) and Qwen4-Max (+6.7), but leaves -10 to -20 points for the other three. [FT Table 8] — [2612.30583](https://arxiv.org/abs/2612.30583)

**Reasonably solved, in the terminal and code domains**
- Producing executable tasks with a passing reference solution, cheaply and at scale (RST, AutoEnvScaling, GEvol above).
- Lowering strong models' pass rate by 10 to 40 points.
- Keeping training tasks near 50% success and gaining from it.

**Open, in the authors' own words**
- Passing validation does not guarantee correctness: reference and do-nothing checks cover little of what agents can do, and generated tests can miss wrong answers or reject valid ones. [FT] — [AutoEnvScaling](https://arxiv.org/abs/2610.14163)
- "Making a task easier is easy but making it harder is hard." [FT] — [ArtRL](https://arxiv.org/abs/2612.21970)
- How far the initial seeds shape later generations is an open question. [FT] — [RTE](https://arxiv.org/abs/2612.10994)
- Gains shrink after a few rounds because the proposer finds fewer learnable tasks for a stronger solver; it also needs a base model that already completes some tasks. [FT] — [RIPPLE](https://arxiv.org/abs/2612.31742)
- Evaluation is limited to Terminal-Bench 1.0 and 2.1; other benchmarks are future work. [FT] — [GEvol](https://arxiv.org/abs/2612.29820)
- Cross-domain training gains are not yet shown. [FT] — [AutoEnvScaling](https://arxiv.org/abs/2610.14163)

### Inferences
- **No paper found passes *unmodified* tasks through its own accept/reject step** to measure how many would be wrongly called harder. ArtRL's 24.4% is the nearest published number and should be cited. The gap is real but narrower than "nobody considered chance".
- The proposal's gap 3 ("nobody explains why it is harder") is partly filled by Depth, GEvol's decoupling test and DeeperSWE's warning control, all in terminal or code. It remains open for shopping and household tasks.
- The proposal's net-difficulty control (subtract the effect of a redundant requirement) has a close relative in DeeperSWE's warning control. Cite it.

### Gaps
- The "no null control" finding rests on keyword search (placebo, unchanged, no-op, selection noise, by chance, re-probe and similar), not on reading every paper in full.
- I found no head-to-head replication explaining why Environment Evolution and ArtRL disagree about solver feedback. Their co-evolution set-ups differ.

## 4. Which industrial and frontier-lab reports describe such pipelines?

### Takeaway
Labs describe large synthesis pipelines, but mostly *filter* by pass rate rather than edit tasks to be harder. DeepSeek-V3.2 is the clearest report of iterative hardening. The more detailed hardening methods come from company research papers, not model reports.

### Cited Findings
- **DeepSeek-V3.2** (Dec 2025): an agent proposes a simple task with solution and verifier, then "iteratively increases the difficulty" and updates both. Only tasks with non-zero pass@100 are kept: 1,827 environments, 4,417 tasks. Pass@1 on 50 samples: 12% (V3.2-Exp), 34% (Sonnet 4.5), 51% (Gemini 3.0 Pro), 62% (GPT-5-Thinking). RL on them improves Tau2Bench, MCP-Mark and MCP-Universe. [FT] — [2512.02556](https://arxiv.org/abs/2512.02556)
- **GLM-5** (Feb 2026): search questions are dropped if a tool-free model answers any of 8 tries, or an early agent solves them in a few steps, then checked for unique answers. Terminal tasks go through a refine agent. [FT] — [2602.15763](https://arxiv.org/abs/2602.15763)
- **Qwen3-Coder-Next** (Mar 2026): estimates each task's pass rate and removes both easy ones and "noisy failure cases". [FT] — [2603.00729](https://arxiv.org/abs/2603.00729)
- **Kimi K2** (Jul 2025): keeps only prompts of moderate difficulty by the SFT model's pass@k. [FT, partial] — [2507.20534](https://arxiv.org/abs/2507.20534)
- **Kimi K3** (2026): tasks synthesised from a self-expanding knowledge graph. The sections I read describe no step that edits a task to be harder. [FT, §4.2 partial] — [K3 report, Moonshot GitHub](https://github.com/MoonshotAI/Kimi-K3)
- **INTELLECT-4** (Prime Intellect): about 14,500 synthetic SWE tasks in three bands by 8 reference attempts (45% easy, 28% medium, 27% hard). During RL the model solved about 40% of the tasks the reference never solved. [FT] — [report PDF](https://www.primeintellect.ai/papers/intellect-4.pdf)
- **LongCat-Flash-Thinking-2601** (Meituan, Jan 2026): selects tasks that are neither trivial nor prohibitive by pass rate; curriculum over difficulty and capability. [FT, partial] — [2601.16725](https://arxiv.org/abs/2601.16725)
- **ROME** (Dec 2025): keeps about 2K instances of moderate difficulty by pass rates of several models. [FT, partial] — [2512.24873](https://arxiv.org/abs/2512.24873)
- **KAT-Coder-V2.5** (Kuaishou, Jul 2026): difficulty set by parameters such as ratio and tool-chain length; hints recover zero-pass tasks. [FT, partial] — [2607.05471](https://arxiv.org/abs/2607.05471)
- **Skill2Env** (NVIDIA, 19 Dec 2026): 3.4k public skills become 8k terminal environments; a 27B gains 9.0 points on Terminal-Bench 2.1. [ABS] — [2612.31936](https://arxiv.org/abs/2612.31936)
- Company research papers with explicit hardening: Tencent ([2609.04128](https://arxiv.org/abs/2609.04128), [2608.05466](https://arxiv.org/abs/2608.05466)), Microsoft ([2610.14163](https://arxiv.org/abs/2610.14163), [FrogNano 2609.07925](https://arxiv.org/abs/2609.07925)), Google ([2608.19880](https://arxiv.org/abs/2608.19880)), Meta co-authors ([2612.21970](https://arxiv.org/abs/2612.21970)).

### Inferences
- INTELLECT-4's 40% figure warns against reading "0 of 8" as "unsolvable".

### Gaps
- DeepSeek-V4 ([2606.19348](https://arxiv.org/abs/2606.19348)): a keyword search of the full text found no description of synthesising or hardening agent tasks.
- Kimi K2.5 ([2602.02276](https://arxiv.org/abs/2602.02276)): keyword search found nothing relevant either. MiniMax-M3 and Qwen3.5 reports were not located.

## 5. Which surveys cover this, and what open problems do they list?

### Takeaway
At least five surveys from 2025-2026 cover it. They agree on one point: difficulty must be measured relative to the learner and kept separate from validity, and a closed loop needs outside anchors.

### Cited Findings
- **ACE survey** (Huawei and others, Aug 2026), the most relevant. Accuracy is a gate; complexity should be "calibrated relative to the learner" and not raised through superficial length. Horizon and tool-call count are "incomplete proxies". Open challenge: a loop that expands capability "without amplifying errors, narrowing coverage, or forgetting", with fixed anchors such as held-out tasks, because a generator, learner and verifier that adapt together may confirm the same mistake. [FT §5.2, §7.4, §8] — [2608.27260](https://arxiv.org/abs/2608.27260)
- **Agentic Environment Engineering** (Jun 2026) has a section on "difficulty-driven evolution". Its open directions: environment-as-a-service, dynamic and long-horizon environments, multi-agent, neural-symbolic, sim-to-real gap. [FT §7-8, partial] — [2606.12191](https://arxiv.org/abs/2606.12191)
- **Co-Evolution in Agentic Systems** (Aug 2026): asks whether gains transfer to unseen partners and environments and *how each component contributes*; calls for component ablations and held-out evaluators; names evaluator exploitation, partner overfitting and diversity collapse as failure modes. [FT §6] — [2608.10299](https://arxiv.org/abs/2608.10299)
- **Environment Scaling** (Nov 2025, later revised): names the generator-verifier asymmetry (some domains are easy to verify but hard to generate for, others the reverse) and says most adaptive-difficulty methods are limited to verifiable tasks. [FT, partial] — [2511.09586](https://arxiv.org/abs/2511.09586)
- A preprints.org survey (Sep 2026) on environment synthesis, task synthesis and their evolution lists ordering and quality at scale as open. [SNIP; the site blocked access] — [202609.1648](https://www.preprints.org/manuscript/202609.1648)

### Inferences
- The co-evolution survey's call for component ablations and held-out evaluators directly supports a controlled-comparison paper. It is the best citation for why such a study is needed.

### Gaps
- None of the passages I read lists "unmodified-task control" or "selection noise in task hardening" as an open problem. That gap would be this project's own claim and needs its own argument.

## 6. Is there existing work on WebShop or ALFWorld that generates harder variants?

### Takeaway
**Yes for both, and the closest is 11 days old.** RIPPLE uses the same three environments as this project (ALFWorld, ScienceWorld, WebShop) with Qwen3-4B and 8B. What I did not find is anyone adding one public, checkable requirement to a WebShop instruction, proving another product still satisfies it, and measuring paired difficulty on a held-out model.

### Cited Findings

**Both environments**
- **RIPPLE** (18 Dec 2026). A proposer explores the environment and writes tasks; it is rewarded when the solver succeeds on 1 to 7 of 8 attempts. No labels, no given verifier.
  - Test success with Qwen3-4B: ALFWorld 26.9 to 92.5, WebShop 2.2 to 69.5, ScienceWorld 17.0 to 32.4. [FT]
  - Tasks get harder over rounds: the untrained model solves 41.6% of round-1 ALFWorld tasks and 13.0% of round-5 tasks, scored by the official engine. [FT Table 4]
  - Its example of getting harder is mostly composition: one hot bread, then two, then hot bread plus a clean plate. [FT Fig. 2]
  - **On WebShop the proposer reads one product page (title, price, options, features) and writes a short goal from it.** Its prompt contains no existing task and no solver trajectory; the solver reaches it only through a reward for learnable, novel tasks. [FT Tables 5 and 12]
  - So it writes new tasks rather than paired edits of a given task. In round 1, 61.7% of proposed tasks were not solved in any of 8 attempts, and it does not say how many of those are impossible. [FT Table 4] — [2612.31742](https://arxiv.org/abs/2612.31742)
- **EnvHarness** (Google, Aug 2026). Reads trajectories, writes a diagnosis, then reshapes the environment.
  - 100 ALFWorld tasks, 10 rollouts each: share of tasks with success between 0.4 and 0.6 rises from 6% to 80%; mean success goes from 0.74 to 0.48. [FT Table 12]
  - RL with a Qwen3-8B policy: ALFWorld average 85.5 to 88.4; WebShop success 66.0 to 67.4, score 75.6 to 79.2. [FT Table 4]
  - It leaves goals and scorers untouched, so it does **not** add requirements to the instruction. [FT App. G] — [2608.19880](https://arxiv.org/abs/2608.19880)

**ALFWorld**
- **RLAnything** (Feb 2026) rewrites the goal itself. Example: place *Cloth* in toilet becomes place *SoapBottle*, because there are fewer of them; accuracy 0.875 to 0.5. The paper reports an 18.7% ALFWorld improvement for Qwen2.5-7B with the whole system. [FT] — [2602.02488](https://arxiv.org/abs/2602.02488)
- **Explorer-Zero** (Oct 2026): self-play without human tasks reaches 85.07 on ALFWorld and 42.92 on ScienceWorld (Qwen3-4B); RL on human tasks reaches 95.71 and 49.63. [FT Table 1] — [2610.19868](https://arxiv.org/abs/2610.19868)
- **GenEnv** (Dec 2025): an LLM simulates the environment. Abstract claims up to +40.3% over 7B baselines across five benchmarks including ALFWorld. ALFWorld tasks are split into single steps for evaluation. [FT, partial] — [2512.19682](https://arxiv.org/abs/2512.19682)
- **Look Before You Leap** (May 2026): three variants of the 274 ALFWorld test tasks (moved objects, changed preconditions, distractors). Each changes one axis so the cause of a drop is known. [FT App. F] — [2605.16143](https://arxiv.org/abs/2605.16143)
- **AgentRefine** (ICLR 2025): five perturbations of the environment, such as the action description. [FT, partial] — [2501.01702](https://arxiv.org/abs/2501.01702)
- **Lookout** (Nov 2026): ALFWorld can be solved by a fixed search order, and the action list gives information away; adding a decoy list exposes this. [FT, partial] — [2611.38531](https://arxiv.org/abs/2611.38531)

**WebShop**
- **CuES** (Dec 2025) explores WebShop and generates executable tasks; the trained model reaches 64.10% greedy vs 50.96% for Qwen3-235B. Its "Goal Rewrite" step only makes tasks *easier*, by adding hints. [FT] — [2512.01311](https://arxiv.org/abs/2512.01311)
- **Agentic Abstention** (Jun 2026) rewrites WebShop instructions, or deletes the target products and rebuilds the index, to make tasks *impossible* (500 of 1,000). Useful as a method for controlled catalogue edits. [FT] — [2606.28733](https://arxiv.org/abs/2606.28733)
- **ChatShop** (2024) removes detail from WebShop goals so the agent must ask. [SNIP] — [2404.09911](https://arxiv.org/abs/2404.09911)
- Harder shopping benchmarks were built separately, not evolved from WebShop: EComAgentBench [SNIP] — [2606.17698](https://arxiv.org/abs/2606.17698); ShoppingBench (GPT-4.1 below 50%) [SNIP] — [2508.04266](https://arxiv.org/abs/2508.04266); ShoppingComp [SNIP] — [2511.22978](https://arxiv.org/abs/2511.22978)

**Uses both environments but does not make tasks harder**
- Reverse-to-forward curriculum changes the start state [ABS] — [2611.24697](https://arxiv.org/abs/2611.24697); PACE re-practises from states before an error [ABS] — [2612.23090](https://arxiv.org/abs/2612.23090); SPrPO perturbs the model's weights, not the task [ABS] — [2609.34064](https://arxiv.org/abs/2609.34064)

### Inferences
- "Nobody has made harder tasks on WebShop or ALFWorld" would be false. A defensible claim is narrower: *existing WebShop/ALFWorld work uses harder tasks to train better agents; none found measures, with paired and noise-controlled comparisons, which edits really add difficulty and why.*
- RIPPLE and EnvHarness should be the first two papers discussed in any related-work section, ahead of AGNI and TRACE.
- RIPPLE's 61.7% unsolved share in round 1 is an opening: with no verifier it cannot tell "hard" from "impossible". A project that checks solvability against the product catalogue can.

**Which parts of the current proposal survive?**

| Proposal claim | Status after this search | Reason |
|---|---|---|
| Gap 1: nobody tested whether trajectories help | **Must be withdrawn as written** | ArtRL, AutoEnvScaling and GEvol tested it; results conflict with Environment Evolution |
| Gap 1, narrower: which *decision* in a successful trajectory to edit, vs a random one | Still open, as far as found | GEvol's random control is over edits, not trajectory locations |
| Gap 2: nobody controls for chance | **Partly occupied** | ArtRL, Search-RSI and CalibForge measure or admit it; none found calibrates its accept step on unmodified tasks |
| Gap 3: nobody explains why it is harder | **Partly occupied** in terminal and code | Depth, GEvol decoupling, DeeperSWE warning control |
| Held-out model for final difficulty | Weak as a novelty claim | BenchEvolver, AGNI, DeeperSWE and Environment Evolution show drops on uninvolved models |
| One public requirement on WebShop, checked against the catalogue | Still open, as far as found | EnvHarness keeps goals fixed; RIPPLE writes new tasks from a product page; CuES makes easier; Abstention makes impossible |

### Gaps
- The WebShop conclusion rests on three web searches, four arXiv abstract queries (WebShop with "harder", "difficulty", "task generation", "synthes*") and full-text search of the downloaded set. For "harder", the only relevant hit was RIPPLE. Titles from the "difficulty" query were scanned but those papers were not opened.
- RIPPLE's paper shows per-round difficulty growth for ALFWorld in detail. I did not find WebShop task examples in the pages I read, so I cannot say whether its WebShop tasks get harder by gaining attributes. **Check its Appendix D figures and code before claiming novelty on WebShop.**
- RIPPLE, ArtRL, GEvol, RTE, DeeperSWE and Skill2Env all appeared in December 2026 and are recent preprints. I did not check for independent replication.
