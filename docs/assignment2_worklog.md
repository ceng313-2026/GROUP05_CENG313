# Assignment 2 — work log

Running log of experiments for the Assignment 2 report. Newest section last.
Every number below comes from a local BO3 benchmark (`tools/bench.py`) unless
stated otherwise; brackets are 95% Wilson intervals.

## Context: what was tried before (summary from the team)

| Line | Result |
|---|---|
| Top2 Dragapult + Munkidori rule bot (`zipzop`) | ladder 556–605 |
| Lean4 Dragapult rule bot (`dragapult_lean4_noai`) | ladder 611.5 (best own rule bot) |
| Mazlum behavioural cloning (Banette) | ladder 643.1 (best own submission) |
| BC alone in real games | 0/20; MAIN-only + rules 2/20; confidence-gated 9/20 |
| Own PPO (public-PPO init, league, 12 h / 11.8M steps) | 25–44% vs public PPO; checkpoint lost |
| Public PPO piloting meta decks (reference only, not our bot) | 905–1074 on the ladder |

Lessons carried over: 30–50 BO3 local tests are too noisy; the deck matters a
lot; rule tuning plateaued around 600.

Policy: public-PPO bundles (`bots/ppo_meta/*`, `bots/ppo_public`) are used
only as **opponents, benchmarks and data generators**. They are never
submitted as our agent.

---

## 2026-11-24 — Evaluation infrastructure fixes

Two bugs in `tools/arena.py` made every direct local test against public-PPO
bots invalid (via `arena.py`, `tournament.py` or `analyze.py`):

1. **Helper modules removed after loading.** `load_bot` deleted a bot's helper
   modules from `sys.modules`. PPO bundles import their `ptcg` package lazily
   inside `agent()`, so every decision failed and fell back to a random legal
   move. Fix: keep the helpers for bundles that ship a `ptcg/` package (all
   bundles share identical code).
2. **No episode-start call.** On Kaggle every episode (one BO3) starts with a
   deck-select call (`select=None`). PPO bots reset their 600 s overage clock
   and `InfoTracker` on that call. The arena never made it, so the clock ran
   down across matches in the same process and the bot switched to its
   out-of-time random mode. Fix: `play_match` now sends the deck-select call to
   both agents before each match.

`tools/ppo_league.py` ran every cell in a fresh subprocess with `PYTHONPATH`
set, so its results were most likely unaffected.

New tool: `tools/bench.py`. It plays parallel BO3 runs of candidates against
an opponent pool, alternates seats, reports Wilson intervals and writes JSON.

Broken or unsuitable opponents: `ppo_meta/ppo_mega_excadrill` loses to
everything; `benchmarks/external_agents/dragapult_sample` returns invalid
actions.

## Baseline against the public-PPO meta pool (50 BO3 per opponent, 8 opponents)

| Bot | Overall | Notes |
|---|---:|---|
| `zipzop` | 16.0% [12.7, 19.9] | 0–20% vs every real PPO deck |
| `dragapult_lean4_noai` | 16.2% [13.0, 20.2] | same picture |
| `ppo_meta/ppo_dragapult` (reference) | 56.5% [51.6, 61.3] | almost the same deck |

Conclusion: with an almost identical deck the pilot alone is worth about
40 points of win rate. This matches the ladder gap (~600 vs ~1000).

## Experiment 1 — Engine-search counter placement (`bots/zipzop_cs`)

- Phantom Dive places 6 damage counters on the bench, one select per counter
  (context `DAMAGE_COUNTER_ANY`, effect id 121).
- `counter_search.py` enumerates every multiset distribution (≤ 210) on the
  engine's search tree (`search_begin` / `search_step`, ~0.25 ms per step). It
  scores each leaf with prizes taken now plus the next-turn prize threat (knapsack
  over 200 active damage + 60 bench damage, with and without Boss's Orders) and
  penalises counters placed on immune targets.
- The simulation finds immunities automatically, e.g. Crustle ("prevent all
  damage from ex attacks").
- Result: the mirror went 60% vs 45% in the first run but 51% in the rerun, and
  nothing changed against other opponents. **Neutral.** Counter placement is not
  the bottleneck.

## Experiment 2 — Turn-level MAIN search (`bots/zipzop_ts`)

- At every MAIN decision: candidates are the rule policy's top 6 options. Each
  candidate is stepped in the engine, the rest of OUR turn is rolled out with the
  rule policy, and the end-of-turn board is evaluated. The score is averaged
  over 4 determinizations (common random numbers). The rule choice is kept
  unless another candidate beats it by a margin.
- Evaluator (`evaluator.py`): prize race, Dragapult line readiness, board
  damage, next-turn KO threats, opponent energy, hand, bench and deck-out risk.
- About 15% of MAIN decisions changed; ~3.5 s extra per match; no errors.
- Result vs the PPO pool (100 BO3 × 8): **10.5% vs 10.4%** for `zipzop_cs`.
  **Neutral.**

## Experiment 3 — Learned value for the search (`bots/zipzop_tv`)

- Data: `tools/gen_value_data.py` plays PPO-vs-PPO games across 7 meta decks
  (2,519 games, 38,733 end-of-turn states). It records public-information
  features (`value_features.py`, 48 dims) for the player who just ended a turn,
  labelled with the game outcome.
- Model (`tools/train_value.py`, grouped split by game):

  | Model | AUC | log loss |
  |---|---:|---:|
  | logistic regression | 0.819 | 0.509 |
  | MLP (32) | 0.856 | 0.463 |
  | gradient boosting (reference) | 0.865 | 0.450 |
  | MLP, by turn: 1–4 / 5–8 / 9+ | 0.66 / 0.83 / 0.93 | |

  (Previous replay-based value model: AUC 0.68.)
- In the search: **1.4% [0.8, 2.4]** vs the PPO pool, 8% in the mirror. **Much
  worse.**
- Diagnosis: the strongest weights were discard and deck counts ("fewer cards
  spent ⇒ win"). These are correlational. Logging overrides showed the search
  turning PLAY and ABILITY moves into END TURN, so it exploited the bias and
  played passively.
- After dropping `my_discard`, `op_discard`, `my_deck` and `op_deck`: AUC 0.844;
  still below the rule bot (2% / 2% / 20% in a 50-BO3 check).
- Lesson: a value model that predicts outcomes well is not automatically a good
  guide for choosing actions. Search exploits the model's biases.

## Diagnosis — where the games are lost

Per-turn board features, `zipzop` vs `ppo_dragapult` (120 games each, same
opponents; `data/value/diag_*.npz`):

| End of our turn 3 / 4 | zipzop | PPO pilot |
|---|---:|---:|
| Dragapult ex ready (Fire+Psychic attached) | 0.09 / 0.31 | 0.26 / 0.64 |
| Dragapult ex in play but not ready | 0.10 / 0.42 | 0.03 / 0.11 |
| Drakloak in play | 1.23 / 1.12 | 1.60 / 1.47 |
| Active's damage on the opponent's active (×100) | 0.25 / 0.69 | 0.59 / 1.35 |
| Hand size | 4.7 / 4.9 | 5.8 / 6.1 |
| Prizes taken by end of turn 5 | 0.72 | 1.90 |

Total attached energy is the same. The rule bot spreads it over several
Pokémon and often has no ready attacker in the active spot. The PPO pilot
concentrates energy on one attacker and starts attacking about one turn
earlier. → Next step: diagnostic-driven rule fixes (Experiment 4).

## Experiment 4 — Diagnostic-driven rule fix R1: energy concentration (`bots/zipzop_r1`)

Decision logging (`experiments/turn_search/decision_diag.py`, 75 games per
pilot against PPO alakazam, lucario and garchomp):

| Decision (per 75 games) | zipzop | PPO pilot |
|---|---:|---:|
| Attack with Dragapult ex | 145 | 254 |
| End turn without attacking | 166 | 82 |
| Energy to a benched Dragapult ex with 0–1 energy | 65 | 9 |
| Energy to a benched Drakloak | 70 | 115 |
| Energy to Dreepy | 89 | 56 |
| Evolve Drakloak that already has 2 energy | 26 | 58 |

Found in the code: a `+25000` bonus for attaching to *any* Dragapult ex with
< 2 energy, which spread energy over several ex.

R1 change: the top priority goes to the attachment that completes Fire+Psychic
(ex > Drakloak > Dreepy, extra bonus for the active ex). Starting a second
attacker while another line Pokémon is half-loaded is penalised. Empty
Drakloak is preferred over empty ex/Dreepy. The blanket `+25000` was removed.

Result (100 BO3 × 8): **3.4% vs the PPO pool, 37% in the mirror**, vs
`zipzop_cs` at 7.4% / 51%. **Worse.**

The behaviour changed as intended (Dreepy attachments 74 → 22, Drakloak
attachments up), but setup did not get faster. Ready ex at the end of turn 4:
0.23 vs 0.31 for zipzop and 0.64 for PPO. The loaded Drakloak/Dreepy often do
not evolve in time. The bot also has fewer Drakloak in play (1.0 vs 1.5 for
PPO) and a smaller hand (4.4 vs 6.1).

Other checks:
- Evolution target choice is correct: the most-energised evolvable Drakloak is
  chosen. Evolving an empty Drakloak happens when none had energy.
- The extra END TURN decisions are never skipped attacks. In every case the
  active had no usable attack (unpowered Dreepy, Meowth ex, Fezandipiti ex or
  Munkidori; retreat costs 1 and the deck has no switch cards). This is a
  symptom of slow setup, not a separate rule bug.

Takeaway: the gap is spread over the whole setup engine (search-card use,
Drakloak draw ability, hand management, energy timing), not a single rule.
One-rule patches move behaviour but not results.

## Experiment 5 — Teacher distillation (BC + DAgger) into our own network: setup

Decision (2026-11-27): public PPO is used as a **teacher** only. We train our own
network with our own encoder, then add our own layers on top (policy-guided
search, counter search, belief-based determinization, deck choice). Planned
report framing: policy distillation from a public teacher; our contributions
are measured by ablation.

Pipeline (`kaggle/student/`; written by DeepSeek, reviewed and fixed by us):
- `featurizer.py`: our encoder. 147-d global features; 8 card-id bags (hand,
  boards, discards, search deck, looking, context); 64 option slots × 89
  features plus card, target and attack ids; a STOP slot for multi-selects.
- `policy_net.py` / `policy_np.py`: option-scoring MLP with card/attack
  embeddings and a value head. Exported to NumPy so the bot runs without torch.
- `ppo_agents.py`: teacher labeller. It reproduces the teacher's sequential
  pick+STOP decomposition and stores its softmax over legal slots as a soft
  target, updating the teacher's tracker on every decision.
- `datagen.py`: games against the PPO meta-deck pool. With probability beta the
  teacher's move is executed, otherwise the student's (DAgger).
- `train.py`: soft cross-entropy plus value BCE; checkpoint chosen by teacher
  agreement. `evaluate.py`: BO3 against the pool with Wilson intervals.
- `run_pipeline.py`: resumable round-0 BC + 4 DAgger rounds with a time guard
  and a stall watchdog. `kaggle/student_distill.ipynb` runs it on Kaggle.
- The kit is a private Kaggle dataset `arifdayi/transformew-student-kit`, built
  by `tools/make_kaggle_dataset.sh`. Final bot: `bots/student/` (refresh with
  `tools/make_student_bot.sh final/student.npz`).

Bugs found during review and the local mid-size test:
- PLAY options (hand index only, no `area`) mapped to no card (0%). Fixed: all
  option types now resolve to cards. RETREAT/ATTACK now point at the active.
- The best checkpoint was chosen by validation loss, which rises from epoch 2
  while teacher agreement keeps improving. Now chosen by validation top-1.
- Memory: option features are stored as float16, and shards are merged into
  preallocated arrays (peak ~1× instead of 2×).
- Added a pool stall watchdog after an unexplained hang; it could not be
  reproduced afterwards.

Local mid-size test (400 teacher games, 43.9k samples, CPU):
- Teacher in datagen: 59% win rate (consistent with the 56.5% benchmark).
- Student top-1 agreement with the teacher on validation: 61% after 6 epochs
  (hidden 128); 67% after 20 epochs (hidden 192) while train loss keeps
  falling. → data-limited, not capacity-limited.
- Agreement on decisions where the teacher is > 90% sure: 69% off-policy, 59%
  on-policy. MAIN decisions are the weakest (60%).
- Play: 0/30 BO3 (expected at this data size). Executing the student for 50% of
  moves already drops the teacher's win rate from 56% to 12.5% → student errors
  are costly. That is the motivation for DAgger and more data.

Overnight Kaggle configuration: 3,000 BC games + 4 DAgger rounds × 1,200 games
(betas 0.5 / 0.3 / 0.1 / 0.0), hidden 192, 10 + 6 epochs, 20 BO3 per opponent
per round, 50 BO3 per opponent in the final evaluation; ~0.9M samples.

## Experiment 5 — results

Kaggle run 1 (3,000 BC games + 4 DAgger rounds, hidden 192): top-1 agreement
73% → 76.7%, round evaluations 17 → 16 → 22 → 27 → 32%. Run 2 resumed it for
rounds 5–8 (beta 0): top-1 ~78%, flat from round 7 to 8; KL to the teacher 0.41
while the teacher's own entropy is only 0.36.

Local benchmark (50–100 BO3 per opponent, the 7 public-PPO opponents):

| Bot | Overall | alakazam | dragapult | kangaskhan | lucario | festival | garchomp | grimmsnarl |
|---|---|---|---|---|---|---|---|---|
| student after round 4 (`bots/student_r4`, n=700) | 30.9% [27.5–34.4] | 56 | 24 | 4 | 35 | 48 | 25 | 24 |
| student after round 8 (`bots/student`, n=350) | 37.1% [32.2–42.3] | 64 | 48 | 4 | 40 | 60 | 20 | 24 |
| teacher (`ppo_dragapult`) | 56.5% | | | | | | | |

Diagnosis of the plateau: ~9 confident-teacher errors per game, mostly on
PLAY/ATTACH/RETREAT. The featurizer gives bench Pokemon only as averaged card
ids (no per-Pokemon HP/energy) and has no card tracking. Vote splitting between
duplicate options was tested and is not the cause (+0.1 pp).

## Experiment 6 — policy-guided lookahead on top of the student (`bots/student_ts`)

At uncertain single-pick decisions on our turn, compare the student's top-3
options by engine search: determinize hidden cards, apply the option, roll the
student out to the end of our turn, score with the student's value head.

Result (r4 student underneath, 50 BO3 per opponent): **29.4% [24.9–34.4]**
versus 30.9% without search, at ~3.5× the time per match. Neutral to negative,
consistent with Experiments 2–3: a one-turn horizon scored by a weak value head
does not improve on the policy. Not pursued further.

## Experiment 7 — student v2: richer state + transformer (`kaggle/student2/`)

Motivation: the v1 plateau analysis (Experiment 5). Changes:
- Featurizer: one token per Pokemon in play (card, zone, tools, HP, damage,
  attached energy by type, status, and per attack: affordable, damage, missing
  energy, can KO), one token per distinct (zone, card) for
  hand, discards, `select.deck`, looking, our unseen cards and known prizes.
- Card tracker (`tracker.py`): our unseen cards, exact face-down prizes when the
  deck is revealed, opponent hand cards revealed by logs, last attacks and
  supporters of both sides.
- Options point at the token they refer to; strategically identical options are
  merged into one class (teacher probabilities summed).
- Network: 3-layer pre-LN transformer (d=192, 6 heads) over the tokens with a
  readout token; option queries attend to each other plus a STOP query.
- Pipeline: 14 opponent decks for data generation (7 for evaluation, as in v1),
  random seat, EMA weights, AMP, cosine schedule, validation split by game.
  6,000 BC games + 6 DAgger rounds × 2,400 games (betas 0.3, then 0).

Bugs found during the run: round evaluations used all 14 opponents instead of
the 7 (fixed); the flat training data was widened to int64/float32 on the GPU
(3.1 GB for 613k samples, would not fit after six rounds; now kept as
int16/float16 and widened per batch, 1.36 GB). Also found: `tools/bench.py`
workers each opened 32 torch threads (now pinned to one, ~10× faster).

Round 0 (behaviour cloning only, 613k samples, trained locally on an RTX 5070 Ti):

| | v1 round 0 | v1 final (round 8) | v2 round 0 |
|---|---|---|---|
| top-1 agreement with teacher | 73% | 78% | **79.5%** |
| KL to teacher | — | 0.41 | **0.28** |
| bench vs 7 PPO opponents | — | 37.1% | **38.3% [33.3–43.5]** |

v2 round 0 by opponent: alakazam 64, dragapult 44, kangaskhan 8, lucario 32,
festival 54, garchomp 28, grimmsnarl 38. Behaviour cloning alone already
matches v1 after eight DAgger rounds.

DAgger rounds (beta 0.3 in round 1, then 0; 50 BO3 per opponent, 7 opponents):

| Model | top-1 | bench | alakazam | dragapult | kangaskhan | lucario | festival | garchomp | grimmsnarl |
|---|---|---|---|---|---|---|---|---|---|
| v2 round 0 | 79.5% | 38.3% [33.3–43.5] | 64 | 44 | 8 | 32 | 54 | 28 | 38 |
| v2 round 1 | 80.6% | 48.3% [43.1–53.5] | 72 | 46 | 6 | 44 | 78 | 48 | 44 |
| v2 round 2 | — | 48.1% [43.0–53.4] | 64 | 60 | 8 | 49 | 58 | 50 | 48 |
| v2 round 3 | 82.0% | 48.7% [43.5–53.9] | 64 | 46 | 8 | 51 | 70 | 50 | 52 |
| teacher (`ppo_dragapult`, same 7 opponents) | — | 50.3% [45.1–55.5] | 64 | 44 | 14 | 58 | 66 | 52 | 54 |

The teacher's earlier 56.5% was measured on 8 opponents including the broken
`ppo_mega_excadrill`; on the 7 working opponents it is 50.3%. From round 1 on,
the student is statistically level with its teacher: distillation has done
what it can, and further gains need something beyond imitation.

Rounds 4–6 and the final model (BC + 6 DAgger rounds; the final model is trained
from round 6 for 8 epochs on all 2.07M samples):

| Model | top-1 | bench | alakazam | dragapult | kangaskhan | lucario | festival | garchomp | grimmsnarl |
|---|---|---|---|---|---|---|---|---|---|
| v2 round 6 | — | 54.0% [48.8–59.1] | 80 | 42 | 6 | 68 | 68 | 60 | 54 |
| **v2 final model** | 83.7% | **58.9% [53.6–63.9]** | 76 | 68 | 10 | 66 | 88 | 54 | 50 |
| teacher | — | 50.3% [45.1–55.5] | 64 | 44 | 14 | 58 | 66 | 52 | 54 |

Repeat benchmarks (the engine shuffles differ per run, so a rerun is an
independent sample) shrink this gap:

| Bot | run 1 | run 2 | pooled (n=700) |
|---|---|---|---|
| v2 final model | 58.9% | 52.0% | **55.4% [51.7–59.0]** |
| teacher | 50.3% | 55.1% | 52.7% [49.0–56.4] |
| bigger model (d=288, 4 layers, all shards, top-1 84.2%) | 55.7% | | |
| ensemble final + bigger | 56.3% | | |

So the student is level with its teacher, perhaps slightly ahead (+2.7 points,
within noise); a single 350-match run has a ±5-point interval and is not enough
to rank close models. A bigger network with higher teacher agreement did not
play better, so imitation accuracy is no longer the bottleneck. Mega Kangaskhan remains a near-certain loss for
both (deck matchup).

Pipeline bug: the run's automatic `final/` bundle picked round 0, because round
0 had been evaluated on 14 opponents (before the fix) and the selection compared
it with 7-opponent evaluations. The bundle was not used.

Ladder (first hour, 2026-12-07 ~04:15): `student2_r3` 836.0 (6/9 games won),
`student2_ens123` 749.1 (8/12). Previous best own bot: 643.1.

## Experiment 8 — RL fine-tuning on game outcomes (`kaggle/student2/rl.py`)

Idea: push the student beyond the teacher with policy gradient. The student
plays at temperature 1 against the 14 opponents; each of its picks is stored
with the game result. Advantage A = won − value of a frozen reference model.
Loss: policy term + 0.1 · KL(reference ‖ policy) + 0.25 · value BCE;
2,400 games and one epoch per iteration, lr 2e-5.

- Plain REINFORCE (from round 3) collapsed: on-policy win rate 51.7 → 49.5 →
  18.9%, KL to the reference 7.6. With negative advantages the −A·log π(a) term
  is unbounded below and drove probabilities of losing moves to zero.
- With a PPO ratio clip (ε = 0.2, frozen per-iteration data model; from the
  final model): stable (KL ≤ 0.03), but the on-policy win rate stayed flat
  (54.3, 55.5, 54.5, 53.4, 52.4, 53.8%), and the argmax bench after 6 iterations
  fell from 58.9% to **50.9% [45.6–56.1]**.

Conclusion: game-outcome policy gradient with ~15k games is too noisy to
improve a policy at this level (one reward for ~100 decisions per game) and
slowly degrades it. Not pursued further; the distilled final model stays best.

---

## Experiment 9 — Hydrapple-weighted DAgger (`bots/student2_hyd`)

Ladder check (2026-12-07): ~25% of ladder games are vs Hydrapple, and student2_final won 1/5,
ens_fb 0/4. The public Hydrapple bot (kernel `yinghualengyue/ptcg-strong-agent-build`) uses the
**same model.pt as our teacher**; only the deck differs. So the student lost because it never saw
that deck in training, not because the opponent is a stronger player.

Setup: the local student2 run (rounds 0–6) plus rounds 7–8, 3000 games each, with the Hydrapple
list added to the opponent decks and weighted 14:1 (`--opp-weights hydrapple=14`, ~50% of
games). `model_final` = 8 epochs on all 9 shards.

Ladder-mix bench (`tools/bench.py --opp-weights bots/ladder_opps/weights.json`: teacher model +
the most common ladder list per archetype, weighted by ladder frequency; 600 BO3 per candidate,
`results/bench_ladder_hyd.{log,json}`):

| Bot | Ladder mix | Hydrapple | Kangaskhan | Lopunny | Alakazam | Dragapult |
|---|---|---|---|---|---|---|
| student2_hyd (model_final) | **51.8 ± 3.8** | **41.2** | 38.6 | 21.9 | 59.6 | 58.7 |
| student2_hyd_r8 | 50.5 | 41.2 | 36.4 | 12.5 | 59.6 | 58.7 |
| student2_final | 43.5 | 19.1 | 31.8 | 15.6 | 57.0 | 59.8 |
| teacher ppo_dragapult (baseline run) | 49.0 | 36.0 | 48.9 | 46.9 | 50.9 | 59.8 |

The student now beats its teacher on the ladder mix (+2.8 points, within noise but on the
weak side the gap closed by 22 points on Hydrapple) without losing elsewhere. Remaining gaps:
Kangaskhan and Lopunny ladder lists, which the student never saw in training. Submitted as
ref 59509593 on 2026-12-07: ladder 1232.1 a few hours later (first 8 games won), vs 878.3 for
student2_final and 905–1074 for public PPO bundles.

## How to describe this work honestly (for the report)

- The method is **knowledge distillation + DAgger** from a public PPO agent (`ppo_dragapult`,
  public Kaggle bundle), which must be cited as the teacher. The deck is the teacher's deck.
- What is ours: the network architecture (per-Pokemon tokens, card tracker, 3-layer
  transformer), training from scratch (no teacher weights copied), the DAgger pipeline with a
  wide opponent pool and opponent weighting, the ladder-mix benchmark, and the diagnosis that
  ladder losses came from unseen deck lists.
- What the student gains over the teacher comes from better generalisation of the teacher's
  knowledge, not new knowledge: our attempts to go beyond the teacher (Exp 6 search, Exp 8 RL)
  failed and are reported as negative results.
- Note: the strongest ladder opponents are themselves copies of the same public model with
  different decks.

## Experiment 10 — ladder-list DAgger (`bots/student2_lad`)

The ladder lists of Kangaskhan, Lopunny, Dragapult, Alakazam, Slowking, Lucario and Grimmsnarl
differ from the public-PPO decks in the kit (Lopunny was missing entirely). They were added as
`opp_ladder_*` decks; rounds 9–11 (3000 games each) weighted Lopunny 10, Kangaskhan 10, Dragapult
mirror 8, Hydrapple 6, other ladder lists 3, old decks 1. `model_final` on 12 shards.

Ladder-mix bench, 600 BO3 each (`results/bench_ladder_lad.*`): **student2_lad 57.2 ± 3.8** vs
student2_hyd 52.2. Lopunny 41 vs 16, mirror 72 vs 65, Hydrapple 45 vs 40; Kangaskhan unchanged
(37.5 vs 38.6; the teacher gets 49). Same lesson as Exp 9: the gaps were unseen deck lists.

Side tests: going second instead of first: 47.9 vs 53.2 (`results/bench_go_second.*`), keep
going first. The teacher-piloted ladder Excadrill list loses 100% to both students, so the strong
Excadrill bots on the ladder (2 losses) cannot be reproduced locally with the teacher model.

## Experiment 11 — determinized rollout search (`kaggle/student2/search2.py`, `bots/student2_srch`)

At uncertain single-pick decisions (top-2 policy gap < 0.3, contexts MAIN/switch/target/attack),
the student's top-3 options are tried in the engine's search API over up to 6 determinizations
(opponent hidden cards sampled from the best-matching known ladder list), the game is rolled on
with the student playing both sides, and the leaf is scored by prize and damage difference
(optionally mixed with the value head). Budget 1 s per decision, 240 s per BO3.

Ladder mix, 420 BO3 each, lad model underneath (`results/bench_search_*`):

| Variant | Ladder mix |
|---|---|
| no search (student2_lad) | **57.4 ± 4.6** |
| horizon = through opponent's turn, heuristic leaf | 54.0 |
| horizon = our turn only, heuristic leaf | 50.8 |
| through opponent's turn, 0.5 value + 0.5 heuristic | 47.6 |

Search is ~12x slower and worse in every variant; mixing in the value head is worst again. With
the student as both rollout policy and opponent model, the search mostly amplifies its own
errors; a short-horizon prize/damage heuristic rewards greedy play. Not pursued further.

## Experiment 12 — Kangaskhan-weighted rounds and a lad+kan ensemble

Rounds 12–13 (3000 games each, ladder Kangaskhan list weighted 20, ~45% of games), trained on rounds
5–13 only (to cap RAM): `student2_kan`. Ladder mix (600 BO3): kan 57.8 / 57.2 vs lad 57.1 / 58.0, and
Kangaskhan 44 / 46 vs lad 48 / 50: no measurable gain. The ensemble of lad and kan (mean of logits)
scored 59.4 then 56.2 in two runs while lad scored 58.0 then 60.8: no gain either. Pooled over five
runs student2_lad sits at ~58 on the ladder mix (the teacher: 49). More DAgger rounds on the same
teacher no longer move the needle; the remaining Kangaskhan gap needs something else.

## Ladder analysis 2026-12-08 morning — the Kangaskhan-Crustle wall

`student2_hyd` on the ladder: 27/45 (Alakazam 12/18, mirror 4/8, Hydrapple 3/6, Kangaskhan 0/2,
Excadrill 1/3); rating 1232 after its first 8 games, 900 after 45. Splitting the "Mega Kangaskhan"
games by deck list shows two different decks: the Ogerpon list we trained against, and a
Crustle/Dwebble list (11 of 25 Kangaskhan games) that we never modelled. Crustle's ability
"Mysterious Rock Inn" prevents all damage from attacks by Pokemon ex, and our main attacker is
Dragapult ex. Locally (teacher model piloting that list, 60 BO3): student2_lad 8%, student2_hyd
10%, the teacher 12%. This is a deck/strategy limit that imitation of this teacher cannot remove.
With this list added to the ladder mix (`bots/ladder_opps2/weights_v2.json`), student2_lad scores
52.5 ± 3.7 vs student2_hyd 48.4.

## Ladder analysis 2026-12-09 — Hydrapple, Kangaskhan and a deck A/B

**Ladder state.** `student2_lad` 34/60 (57%, rating 857), `student2_hyd` 39/75 (52%, 870). A teammate's newer
submission took one of the two active slots, so hyd stopped playing. Share of all ladder games lost (lad + hyd, 135
games): Hydrapple 16%, Alakazam 10%, mirror 7%, Kangaskhan 4%. The v2 bench gives the same order.

**Hydrapple.** Starting second vs Hydrapple looked fatal on the ladder (lad 1/10, hyd 2/7), but local single games
show no turn-order effect (lad first 65/150, second 78/150). Replaying ladder Hydrapple players' observations through
the public model reproduces 611 of their 626 decisions (control: our bot reproduces its own ladder decisions 150/150),
so they are the same pilot as our local opponent. Overall ladder vs Hydrapple (41%) matches the bench (~45%); the
start-second split was the most extreme of many post-hoc slices (p ≈ 0.02). The best old Dragapult submission still
on the ladder (Petit Canard) goes 7/18 vs current Hydrapple, so no better Dragapult demonstrator exists for it.

**Kangaskhan.** The Kangaskhan list at high rating is the Ogerpon list, identical to our local opponent's list, but
its pilots are not the public model (decision agreement 43–71%; #1 knshnb 57–69%). knshnb beats Dragapult by
dragging a weak basic active with Boss's Orders and locking it with Pecharunt's Poison Chain (poison and no retreat).
Our deck has no switching card. Kangaskhan players in our rating band never used Poison Chain.

**Deck A/B with the teacher piloting** (no training; v2 mix, 2 x 600 BO3 per deck):

| Deck | Ladder mix | vs Kangaskhan-Crustle (n = 70) |
|---|---|---|
| base | 50.5 ± 2.7 | 13% |
| −Rosa's Encouragement +Chi-Yu | 48.0 ± 2.7 | 60% |
| also −1 Night Stretcher +Team Rocket's Watchtower | 49.1 ± 2.7 | 54% |

Chi-Yu's Ground Melter (120 damage with any Stadium in play; Crustle is weak to {R}) one-shots Crustle, which blocks
all damage from Pokemon ex attacks. The overall differences are within noise, and the other per-opponent gaps flip
between runs. Rosa's Encouragement was the least-used card (21% of games, median turn 10). Watchtower brought no gain
against the local Kangaskhan.

## Experiment 13 — DAgger with the Chi-Yu deck (`bots/student2_chiyu`, `bots/student2_chiyu_r2`)

We resumed `student2_lad`'s run and swapped the student deck to the Chi-Yu list (−Rosa's Encouragement, +Chi-Yu).
Three rounds weighted toward Kangaskhan-Crustle (r12–14) gave `student2_chiyu`. Two more rounds weighted toward
Hydrapple and Alakazam (r15–16) gave `student2_chiyu_r2`. Each round used 3000 games, and we trained only on shards
from round 8 on (RAM).

| Bot | v2 ladder mix | Hydrapple (n = 258) | Kangaskhan-Crustle (n = 70) | Alakazam (n = 234) |
|---|---|---|---|---|
| student2_lad | 58.3 / 57.7 | 38.8 / 39.1 | 20 / 16 | 69 / 65 |
| student2_chiyu | 56.5 / 54.1 | 46.1 / 37.6 | 50 / 46 | 61 / 57 |
| student2_chiyu_r2 | – / 56.0 | – / 40.7 | – / 54 | – / 60 |

Each cell pairs the two benches (2 x 600 BO3 each). The Crustle gain carries over from teacher to student. The
apparent Hydrapple gain in the first bench did not replicate. Overall, the new deck is not better than lad. A second
teacher deck A/B also found no better list: 2 Chi-Yu scored 46.0 and Chi-Yu while keeping Rosa scored 49.7, against
chiyu at 50.0. The teacher cannot use a second copy of a card it was never trained with. With the teacher fixed,
deck changes can fix a matchup the teacher already plays well (Crustle) but cannot add a new plan (Chi-Yu vs
Hydrapple's Grass weakness).

## Experiment 14 — the teacher's own search against Hydrapple

The public bundle ships a rollout search (`ptcg/rl/search_agent.py`). Ladder Hydrapple players run the same public
model, so with the Hydrapple list as the guess pool the search's opponent model is close to exact. If search
improved the teacher here, its picks could become DAgger labels (expert iteration).

| Teacher variant (base deck) | Win rate vs Hydrapple | n (BO3) |
|---|---|---|
| no search | ~43% | 258 |
| rollout search (3 actions × 4 determinisations, horizon 60) | 44.0% [34.7, 53.8] | 100 |
| turn search, depth 2 | 32.0% [23.7, 41.7] | 100 |

Rollout search is no better than the raw policy, and depth-2 turn search is worse. This is the third negative
search result (after Experiments 6 and 11). The search-labelling patch was built but not used.

### Why the Chi-Yu deck did not pay off

None of the 15 public PPO decks contains Chi-Yu, so the teacher was almost certainly never trained with it. Its
Chi-Yu decisions are extrapolation, and DAgger copies them into the student. This fits the teacher-level results
(base deck 50.5, one Chi-Yu 48–50, two Chi-Yu 46). Lesson: with a distilled teacher, deck changes should stay within
cards the teacher has played. A hybrid (lad model by default, the Chi-Yu model only after the opponent shows
Crustle) could keep the Crustle gain, but Crustle is only ~6% of ladder games, so the upside is about 2 points.
