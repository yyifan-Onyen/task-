# Falsification of Claim 1 (where to edit) and Claim 3 (unverified decisions)

Search cut-off: 29 December 2026. "Full text searched" below means: PDF downloaded, all pages extracted, keyword-searched (ablation, random, without/w/o, outcome-only, shortcut, trajectory), and the matching sections read by hand. It does not mean every page was read line by line.

## Verdicts and ranked threats

### Takeaway
**Claim 1 is partly refuted, and must not be used as written.** At least five papers remove the solver's feedback or trajectory from the task author and measure the loss. One paper compares informed, text-only and random edit choice from the same edit list. One navigation paper compares trajectory-derived, outcome-only and random guidance. What was not found is one experiment that puts all four information levels on a shared candidate pool and measures difficulty on an uninvolved solver.

**Claim 3 is partly refuted as an idea, but survives as a specific, systematic procedure.** Turning a lucky or shortcut success into a harder task has been done, once with an explicit worked example (Skill2Env). "Old solution fails, another solution exists" is already a formal acceptance test (AGNI). Not found: mechanically listing the facts an agent never observed before a decision, then adding one public requirement on such a fact.

### Cited Findings
**Claim 1, ranked by threat**
1. GEvol (18 Dec 2026): random vs text vs graph-guided choice from the same legal edit list, plus a no-feedback ablation, both measured by drop in agent success — [GEvol](https://arxiv.org/abs/2612.29820)
2. SENTINEL: "w/o diagnosis" keeps easier/harder/same instructions but hides the trajectory; 60.8 falls to 55.8 — [SENTINEL](https://arxiv.org/abs/2606.12908)
3. WEDGE: trajectory-derived weakness vs success/failure-only vs random, matched budgets, embodied navigation — [WEDGE](https://arxiv.org/abs/2610.19420)
4. AutoEnvScaling: past solver trajectories removed from the proposer's workspace; loses 3.6 and 6.7 points — [AutoEnvScaling](https://arxiv.org/abs/2610.14163)
5. EvoMCP: "w/o student feedback" loses 2.0 to 4.4 points — [EvoMCP](https://arxiv.org/abs/2610.41479)
6. CalibForge: No Solver 17.60 vs Single Solver (outcome plus trajectory) 23.97 — [CalibForge](https://arxiv.org/abs/2608.06352)
7. Environment Evolution for Terminal Agents: a trajectory-free method beats a trajectory-guided co-evolution baseline, i.e. evidence in the opposite direction — [Environment Evolution](https://arxiv.org/abs/2609.04128)
8. Socratic-SWE: trace-distilled skills vs manual skills, 50.40 vs 48.00 — [Socratic-SWE](https://arxiv.org/abs/2606.07412)

**Claim 3, ranked by threat**
1. Skill2Env: hardens a task because a rollout "succeeded only because" evidence happened to be readable another way — [Skill2Env](https://arxiv.org/abs/2609.33772)
2. AGNI: breaks an assumption used by a successful trajectory; old solution must fail and a fresh solver must succeed — [AGNI](https://arxiv.org/abs/2609.33870)
3. FORT-Searcher: detects answer-before-evidence successes from the trajectory and rewrites the public question — [FORT-Searcher](https://arxiv.org/abs/2606.12087)
4. Recursive Task Evolution: a success that skipped the target skill shows the next task must require it; bypassable edits are rejected — [RTE](https://arxiv.org/abs/2612.10994)
5. WildAWM: a successful rollout that skips a required interface sends the task back for re-authoring — [WildAWM](https://arxiv.org/abs/2610.26828)
6. TraceGym (Dec 2026): builds environments from "verification omission" and "insufficient evidence gathering", but from failures and with the instruction unchanged — [TraceGym](https://arxiv.org/abs/2612.23755)
7. Unearned Passes: labels successes that skipped an available check, then repairs tasks and tests that they stay solvable — [Unearned Passes](https://arxiv.org/abs/2609.34262)
8. Jiang and Bansal 2019: the same logic in multi-hop QA, by editing the context — [Avoiding Reasoning Shortcuts](https://arxiv.org/abs/1906.07132)

### Inferences
- Safer Claim 1 wording: "Prior work shows that solver feedback helps task generation overall, mostly through downstream training gains. We found no work that holds the candidate edits fixed and varies only what the author sees (task text, final outcome, full trajectory, or a random pick), then measures added difficulty on a solver that took no part in authoring or filtering."
- Safer Claim 3 wording: "Prior work hardens tasks after noticing shortcuts, usually by LLM diagnosis and often by changing the environment. We found no work that mechanically identifies information available but never observed before a successful decision, and tests whether one public requirement on it adds difficulty."
- The project's own table needs correcting. `docs/proposal.md` marks CalibForge as only comparing solver models; it does have a no-solver ablation. It marks EvoProbe "no"; it has a with/without-feedback round comparison. It omits GEvol, SENTINEL, WEDGE, EvoMCP, Socratic-SWE, TraceGym, Skill2Env, FORT-Searcher and Environment Evolution. AutoEnvScaling is in `survey.md` without its ablation.

### Gaps
- OpenReview and Semantic Scholar citation graphs were not searched. Two later batches of arXiv API queries failed, so coverage there rests on web search. A very recent or unusually worded paper could have been missed.

## Do any papers ablate trajectory access, outcome-only feedback, or random edit location?

### Takeaway
Yes for trajectory access (several), yes for random edit choice (GEvol), and yes for outcome-only vs trajectory-derived vs random guidance in navigation (WEDGE). None of them isolates the trajectory's effect on edit location with a shared candidate pool.

### Cited Findings
**GEvol (full text searched; method, experiments, Appendix D read)**
- "Text, which receives the same public task information and raw task graph without computed dependency guidance, and Random, which randomly selects from the same legal edit plans." All three use the same construction and validation — [GEvol §5.3](https://arxiv.org/abs/2612.29820)
- Success drop on all 89 Terminal-Bench 2.1 tasks: GPT-6 Luna Random 6.4, Text 12.4, Graph 15.7 points; Claude Haiku 5.5 Random 18.7, Text 21.3, Graph 33.3 — [GEvol Fig. 3](https://arxiv.org/abs/2612.29820)
- On the 37 tasks valid for all three (lower is harder): Luna 51.35 / 45.95 / 37.84; Haiku 35.14 / 29.73 / 27.03 for Random / Text / Graph — [GEvol Table 3](https://arxiv.org/abs/2612.29820)
- Feedback ablation on 30 tasks: "Without Feedback achieves success rates of 46.67% and 56.67%, which are 10.00 and 13.33 points higher than GEvol, respectively" — [GEvol §5.4](https://arxiv.org/abs/2612.29820)
- The feedback "reports the outcomes of the original and added checks, along with execution issues such as failed operations and unsatisfied dependencies" — [GEvol §4.4](https://arxiv.org/abs/2612.29820)
- Leaves open: the guided signal is a dependency graph built from public task materials, not a solver trajectory. Outcome and execution detail are removed together.

**SENTINEL (full text searched; method and ablations read)**
- "W/o diagnosis builds each new task with only a generic instruction (a new task in the same situation, or an easier or a harder variant), without the agent's trajectory or any analysis." — [SENTINEL §4.4](https://arxiv.org/abs/2606.12908)
- Banking test pass rate: GRPO 55.8, full 60.8, w/o diagnosis 55.8. "Without the diagnosis, the constructor never sees how the agent failed, so its tasks miss the agent's actual mistakes" — [SENTINEL Table 5](https://arxiv.org/abs/2606.12908)
- Leaves open: outcome is training gain, not added difficulty; no random-location arm; diagnosis and raw trajectory are removed together.

**WEDGE (full text searched; method and experiments read)**
- "The hard-mined baselines choose training data based only on whether the agent succeeds or fails, without using any weakness features." Budgets are matched — [WEDGE §4.1](https://arxiv.org/abs/2610.19420)
- ProcTHOR success, random / outcome-only / WEDGE round 1: DD-PPO 82.3 / 82.4 / 85.4; Uni-NaVid 46.6 / 53.1 / 54.5; Gemini 40.7 / 41.8 / 43.7 — [WEDGE Table 1](https://arxiv.org/abs/2610.19420)
- Leaves open: navigation agents, training gain only. The outcome-only arm reuses hard episodes, while WEDGE also generates new environments, so information and generation are mixed.

**AutoEnvScaling (full text searched; §3 to §4.4 and Appendix D read in part)**
- "We also performed an ablation by removing past solver trajectories from the proposer's workspace. Qwen3.5-35B-A3B's score then drops by 3.6 points with GPT-5.6-sol and 6.7 points with Claude Opus 5" (38.9 to 35.3; 39.3 to 32.6) — [AutoEnvScaling §4.2, Table 3](https://arxiv.org/abs/2610.14163)
- Normally each assignment "gives the solver's pass rate and most common failure on it" — [AutoEnvScaling §3](https://arxiv.org/abs/2610.14163)
- Leaves open: the paper does not say whether the pass rate stayed visible in the ablation. Training gain only.

**EvoMCP (full text searched; ablation section read)**
- Without student feedback, target selection, seed selection, planning and construction "exclude student outcomes and capability diagnoses". Full vs without: Toolathlon 46.6 / 42.2, MCPMark 60.6 / 58.2, MCP-Atlas 68.4 / 66.4 — [EvoMCP Table 2](https://arxiv.org/abs/2610.41479)
- Leaves open: outcomes and diagnoses are removed together.

**CalibForge (full text searched; §3.4 read)**
- "No Solver omits external solver feedback." In Single Solver the author "receives the solver's pass/fail outcome and execution trajectory". Terminal-Bench 2.1: 17.60 vs 23.97; multi-solver 29.21; contrastive 30.71 — [CalibForge Table 3](https://arxiv.org/abs/2608.06352)
- Leaves open: outcome and trajectory are removed together.

**Socratic-SWE (full text searched; §5 and Appendix D read)**
- Replacing trace distillation with manual skills: 50.40 to 48.00; removing the skill registry: 46.20 (SWE-bench Verified) — [Socratic-SWE Table 2](https://arxiv.org/abs/2606.07412)

**EvoProbe (full text searched; §2.3 to §4.3 read)**
- Compares 18 round-1 with 18 round-2 tasks: "All other generation settings are held constant, with Diagnostic Feedback introduced only in R2." Mean outcome 4.07 to 3.59; mean Pass@3 23.61% to 19.44% — [EvoProbe §4.3](https://arxiv.org/abs/2610.19433)
- Leaves open: feedback mixes phase scores with trajectory summaries; the tasks are new, not edits of paired parents.

**Environment Evolution for Terminal Agents (full text searched; baselines read)**
- Its Co-evolution baseline analyses failed trajectories into a "weakness bank"; its own method works "without target-agent rollouts". Peak Terminal-Bench 2.1: 71.5 and 64.9 vs 62.9 and 55.1 for Co-evolution — [Environment Evolution §5](https://arxiv.org/abs/2609.04128)
- The two arms also differ in evolution depth and scheduling, so this is not a clean trajectory ablation.

**TraceGym (full text searched; method, controls, taxonomy read)**
- Same 225 source tasks without the added file: 51.9; full method: 56.2; base: 48.8 (Terminal-Bench 2.1). This tests the edit, not the trajectory — [TraceGym Table 3](https://arxiv.org/abs/2612.23755)

**Listed papers where no such ablation was found in the full text**
- AGNI, TRACE and TURTLE: no trajectory, outcome-only or random-location ablation. TURTLE's ablations vary the solver model — [AGNI](https://arxiv.org/abs/2609.33870), [TRACE](https://arxiv.org/abs/2510.00415), [TURTLE](https://arxiv.org/abs/2610.27307)
- RTE: no ablation section; it compares with RST, described as "recursive task generation without learner-guided skill targeting" (48.31 vs 62.64 pass@1), with different data sizes — [RTE Table 2](https://arxiv.org/abs/2612.10994)
- BenchEvolver: memory ablation only (GPT-5.4-mini yield 17/22, 16/23, 12/20 vs 13/22, 15/23, 9/20 memory-free). Memory includes pass rates and observed errors — [BenchEvolver Table 1](https://arxiv.org/abs/2606.01286)
- TASTE ablates its sequence model; Tiper ablates its validity checks; Envs-FORGE's "ablations" vary benchmark and model size — [TASTE](https://arxiv.org/abs/2605.28556), [Tiper](https://arxiv.org/abs/2610.16155), [Envs-FORGE](https://arxiv.org/abs/2608.14312)

**Adjacent**
- A red-teaming paper has a literal outcome-only arm that "removes node traces and derived summaries": attack success 81.5 vs 84.5. It edits workflows, not tasks — [L2C Table III](https://arxiv.org/abs/2611.24221)
- Environment Duels shows authors other models' play, including "shortcuts the solvers found"; no-hint pass rate falls 84.9% to 78.5% after one revision. No blind-revision control was found — [Environment Duels](https://arxiv.org/abs/2610.30116)

### Inferences
- SENTINEL's "w/o diagnosis" is close to an outcome-only arm, because the choice of easier/harder/same still appears to follow pass status. The paper does not call it that.
- GEvol already weakens any claim that "random edit location has never been tested". The project's random arm is still useful as a control, but not new in itself.
- The mixed direction of evidence (Environment Evolution vs the others) is a good motivation for a controlled test.

### Gaps
- HardGen ([2601.01498](https://arxiv.org/abs/2601.01498)), GenEnv, COvolve, SPADE, NexForge and SkillSynth were not checked for these ablations; only search summaries were seen, or the PDF was downloaded but not read.
- Capability-Targeted TRACE ([2604.05336](https://arxiv.org/abs/2604.05336)) was keyword-scanned only.

## Does any work find shortcut, lucky or unverified decisions and then generate tasks from them?

### Takeaway
Yes. Several systems do this through LLM diagnosis or fixed gates. None found combines mechanical detection of unobserved information, a single added public requirement, a failing old solution and a verified alternative.

### Cited Findings
**Skill2Env (full text searched; §4.3, §5.5, Appendix E.6 read)**
- Diagnosis checks "whether intended challenges are bypassed through shortcuts" — [Skill2Env §4.3](https://arxiv.org/abs/2609.33772)
- Worked case: "the rollout succeeded only because the relevant evidence happened to remain directly readable through an alternative interface." Response: "To make this weakness consequential, the hardened task places required evidence in a text-less scanned PDF" — [Skill2Env App. E.6](https://arxiv.org/abs/2609.33772)
- From a full-credit rollout: "New requirements make previously straightforward checks consequential", e.g. putting a rate only in a signed amendment. The paper calls this "hardening informed by a successful rollout" — [Skill2Env App. E.6](https://arxiv.org/abs/2609.33772)
- 500 paired tasks: full-credit rate 48.40% to 24.80% to 15.40% over two rounds, measured with DeepSeek-V4-Flash while Qwen3.6-35B-A3B was the hardening solver — [Skill2Env §5.5](https://arxiv.org/abs/2609.33772)
- Leaves open: many changes at once, workspace edited too. No replay test that the old solution fails was seen in the sections read.

**AGNI (full text searched; Appendices C and H read)**
- Prompt: "Find an assumption used by successful trajectories ... It must not be required by the evaluator. Break only that assumption ... and force a different solution path" — [AGNI App. H](https://arxiv.org/abs/2609.33870)
- Accepts only if "the original reference fails" and, among fresh trajectories, "at least one passes" — [AGNI App. C.4](https://arxiv.org/abs/2609.33870)
- Leaves open: the change is hidden by design ("not announced, described, or hinted at in the instruction"). It breaks assumptions about the environment and does not test whether the agent had observed the relevant fact.

**FORT-Searcher (full text searched; §2 to §4, Appendix C.5 and D.6 read)**
- Records "whether the model names the gold answer before it first appears in retrieved evidence" on successful trajectories — [FORT §2.4](https://arxiv.org/abs/2606.12087)
- "Adversarial refinement uses the solver's trajectory to identify clues that expose an answer too early"; the public question is then rewritten — [FORT App. C.5](https://arxiv.org/abs/2606.12087)
- Shortcut-prone drafts: retrieval calls 28.7 to 55.6, answer first seen at round 5.4 to 12.1 — [FORT Table 4](https://arxiv.org/abs/2606.12087)
- Leaves open: it makes clues vaguer rather than adding a requirement, the answer stays the same, and it covers search questions only.

**Recursive Task Evolution (full text searched; §3 and Appendix A read)**
- "Its success without a probability calculation also showed the Reviewer what needed to change: to give the learner practice in probability, the task would have to require an outcome that depended on it." — [RTE §3.3](https://arxiv.org/abs/2612.10994)
- "If a script can ignore the encoded inputs and still satisfy the public instruction, the Reviewer rejects the graft." — [RTE §3.4](https://arxiv.org/abs/2612.10994)
- Skill gaps include "omitting a necessary check"; flags also come from successful trajectories — [RTE §3.2](https://arxiv.org/abs/2612.10994)
- Leaves open: the target is a skill chosen mainly from failures and moved to another task, not a skipped check on the same task.

**WildAWM (full text searched; gates and Appendix on skills read)**
- "Each successful trajectory must also use every interface declared during task generation"; tasks return "for re-authoring after a successful rollout skips a required interface" — [WildAWM](https://arxiv.org/abs/2610.26828)
- Learned rule: "An MCP message that restates fabricable values can be skipped unless it depends on live values absent from the CLI steps." — [WildAWM Table 18](https://arxiv.org/abs/2610.26828)
- Leaves open: it checks interfaces declared in advance, not decisions discovered in the trajectory.

**TraceGym (full text searched)**
- Codes include B.10 "makes a correctness claim without performing a feasible and materially necessary verification" and B.11 "reaches a substantive decision without gathering enough relevant evidence" — [TraceGym Fig. 9](https://arxiv.org/abs/2612.23755)
- It uses failed runs only, adds one informational file and keeps instruction and verifier unchanged. Base success is 71.4% with the file and 72.2% without: "The file thus does not change task difficulty for Base" — [TraceGym §4.3](https://arxiv.org/abs/2612.23755)

**PLE (full text keyword-searched; Creator–Solver section read)**
- The creator reads "which file it opened, which shortcut or exploit it found", identifies "the component that made the task easy", then modifies the objective or adds grader constraints — [PLE](https://arxiv.org/abs/2610.30537)

**Detection without task generation**
- AgentLens: 10.7% of 1,136 passing SWE-bench Verified trajectories are "Lucky Passes". No task modification found by keyword search — [AgentLens](https://arxiv.org/abs/2605.12925)
- Unearned Passes: PROCESS_SHORTCUT means "Agent skipped an available verification or validation step for a consequential claim or action". Its repairs block leaked answers in three case studies, not skipped checks; one repair "made the task harder, but still solvable" — [Unearned Passes](https://arxiv.org/abs/2609.34262)
- When Agents Commit Too Soon measures commitment from hidden states; DeepRewind repairs premature commitments at run time. Neither was found to generate tasks — [2606.22936](https://arxiv.org/abs/2606.22936), [DeepRewind](https://arxiv.org/abs/2609.36344)
- WebStep shows a shopping agent that adds an item to the cart "WITHOUT VERIFYING" the warranty, as a case study only — [WebStep App. I](https://arxiv.org/abs/2606.15673)

**Related task construction not based on solver trajectories**
- NFTBench pairs differ in one state fact; each side's reference trajectory must fail on the other side — [NFTBench §3.2](https://arxiv.org/abs/2611.35667)
- BreakingWeb changes the website with instruction and success criterion fixed; pass rates fall 22.9 points on average — [BreakingWeb](https://arxiv.org/abs/2609.35814)
- EnvTrustBench generates cases where agents act on an unresolved environment claim: 3,206 of 3,850 runs took the false path. Scenarios are user-defined — [EnvTrustBench](https://arxiv.org/abs/2605.08828)
- The hacker-fixer loop patches verifiers, not task requirements — [Hacker-Fixer](https://arxiv.org/abs/2606.08960)

### Inferences
- Skill2Env is the hardest to argue around, because its example starts from a success that depended on luck. The honest distinction is systematic detection, a single controlled public edit, and a measured effect.
- A reviewer could describe the project as "AGNI with the change disclosed". AGNI's own disclosure result (already in `survey.md`) makes that comparison worth running.

### Gaps
- Lookout ([2611.38531](https://arxiv.org/abs/2611.38531)) was keyword-searched only; no task generation was found.
- Marco DeepResearch ([2603.28376](https://arxiv.org/abs/2603.28376)) uses verifier labels such as "shortcut path" to revise questions; only matching lines were read.

## Is it the same idea under another name outside agents?

### Takeaway
The principle is old: find a shortcut that lets a solver succeed, then change the item so the shortcut fails and the intended route still works. The agent-specific part is reading the shortcut from an interaction trace.

### Cited Findings
- Multi-hop QA: adversarial documents "create contradicting answers to the shortcut but do not affect the validity of the original answer". Figure 1 describes a document that "eliminates this shortcut to necessitate multi-hop reasoning"; 26 of 50 sampled questions had such a shortcut — [Jiang and Bansal 2019](https://arxiv.org/abs/1906.07132) (full text searched, key parts read)
- DiRe gives "an automatic transformation of existing datasets that reduces the amount of disconnected reasoning", by 19 points of answer F1 — [DiRe](https://arxiv.org/abs/2005.00789) (abstract read)
- MuSiQue builds questions where "one reasoning step critically relies on information from another"; a single-hop model drops 30 F1 points — [MuSiQue](https://arxiv.org/abs/2108.00573) (abstract read)
- Contrast sets: "small but (typically) label-changing modifications to the existing test instances", made by dataset authors — [Contrast Sets](https://arxiv.org/abs/2004.02709) (opening pages read)
- Mutation testing: variants that survive the original tests "reveal under-constrained behaviors, which then guide targeted regression test generation". A new test must pass the reference patch and fail a surviving variant. 77% of SWE-bench Verified instances had a survivor; resolved rates of the top 10 agents fall 4.2% to 9.0% — [PROBE, 2604.01518](https://arxiv.org/abs/2604.01518) (abstract read)
- Curriculum design: ACCEL makes "edits (e.g. mutations) to previously high-regret levels", so regret selects levels rather than edit positions — [ACCEL](https://arxiv.org/abs/2203.01302) (keyword-scanned)

### Inferences
- PROBE is the closest non-trajectory analogue: a surviving variant plays the role of the unchecked field, and "passes the reference, fails the variant" mirrors "alternative exists, old solution fails". It tightens tests, while the project states the requirement publicly.
- The paper should cite this lineage and present the contribution as carrying shortcut-blocking into interactive tasks.

### Gaps
- Adversarial filtering and partial-input baselines were not searched in depth.
