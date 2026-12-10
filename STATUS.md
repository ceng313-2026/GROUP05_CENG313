# STATUS — TransforMew / GROUP05_CENG313

Kaggle "PTCG AI Battle Challenge Playground" agent + CENG313 course project.
Team of 3 (Arif, Fariz/"Mazlum" BC line, Yunus). Assignment 2 due 2026-12-30;
competition ends 2027-01-08. Remote: `ceng313-2026/GROUP05_CENG313`.

## Current state (2026-12-10 11:45)
- Approach: distil the public `ppo_dragapult` bundle (teacher, cited, never submitted as ours) into our own
  transformer (`kaggle/student2/`), then DAgger against the ladder's deck lists. Experiments 1–12 and an
  "honest description" section for the report: `docs/assignment2_worklog.md`.
- Yardstick: ladder-mix bench `tools/bench.py --opp-weights <weights.json> --total-matches 600` (teacher model
  piloting the most common ladder list per archetype, weighted by ladder frequency). One run is ±3.8; rerun before
  ranking. `bots/ladder_opps/weights.json` (old mix, most results) and `bots/ladder_opps2/weights_v2.json`
  (adds Excadrill, Abomasnow and Kangaskhan-Crustle; use this from now on).
- **Best bot: `bots/student2_lad`** (`experiments/student2_lad/run/model_final`): old mix pooled ~58 over 5 runs,
  v2 mix 52.5 vs hyd 48.4. Teacher ~49 on the old mix. **Submitted 2026-12-08 09:00, ref 59537119** (smoke ok).
- Ladder 2026-12-09: `student2_lad` 59537119 34/60 (57%, rating 857; Hydrapple 11/27, Alakazam 8/9, mirror 4/7,
  Kangaskhan 2/6) vs `student2_hyd` 59509593 39/75 (52%, 870; Hydrapple 7/13, Alakazam 18/31). lad went 20/30 since
  12-08 evening. hyd stopped getting games (+1 since 12-08): a newer sub `ei_r1_alakazam` 59545771 (public PPO +
  AWR fine-tune, 894) took an active slot. Hydrapple is lad's weak spot (41%) and its most common opponent.
  Check: `tools/ladder_check.py <ref>`.
- Other bots: `student2_hyd` (old mix ~52), `student2_kan` (Kangaskhan rounds, ≈ lad), `student2_ens_lk` (≈ lad),
  `student2_srch` (lad + search2, worse), `student2_hyd_2nd` (go second, worse), older student2_*.
- Negative results: search (Exp 6, Exp 11: every variant below no search), RL fine-tune (Exp 8), bigger model,
  ensembles, extra Kangaskhan rounds (Exp 12). More DAgger on the same teacher has saturated.

## Findings 2026-12-09 (details: `docs/assignment2_worklog.md`, "Ladder analysis 2026-12-09")
- Ladder Hydrapple players ARE the public model (move agreement 91–100%) = our local opp; bench is right there
  (ladder 41% vs local ~45%). The "start second vs Hydrapple 1/10" split was post-hoc noise. No Dragapult player beats
  current Hydrapple (Petit Canard 7/18) → accept the matchup.
- Crustle (our band only): deck fix works. Teacher A/B (`experiments/deck_ab/`, results/bench_deck_ab{,_rep2}.*,
  1200 BO3 each): base 50.5, chiyu (−Rosa's Encouragement +Chi-Yu id 31) 48.0, chiyu_wt (+Watchtower −1 Night
  Stretcher) 49.1, all ±2.7; Crustle 13% → 60% / 54%. Other per-opp gaps are noise; Watchtower adds nothing.

## Next steps
1. **Night 2026-12-10 results** (details `experiments/night/notes_2026-12-10.md`): Chi-Yu deck gives no overall gain.
   - `bots/student2_chiyu` (r12–14 from lad) and `bots/student2_chiyu_r2` (+r15–16, Hydrapple/Alakazam heavy): v2 mix
     ~55 / 56 vs lad ~58 (4 and 2 runs). Only robust effect: Kangaskhan-Crustle ~50 vs lad ~18. Hydrapple unchanged
     (~38–41; the first +7 was noise). Lad stays best; neither submitted.
   - Teacher deck A/B 2 (`results/bench_deck_ab2_rep*`): 2 Chi-Yu 46.0, Chi-Yu keeping Rosa 49.7, chiyu 50.0.
   - Ladder 2026-12-10 03:00: lad 48/90; Hydrapple = 44% of its games, 15/40. Hydrapple is the lever, not Crustle.
   - Kit builder takes `STUDENT_DECK=<csv> KIT_OUT=<dir>`; kit has opp `ladder_kangaskhan_crustle`. Queue for a
     deck variant DAgger: `experiments/night/deck2_queue.sh <deck_ab variant> [run name]`.
   - Search-teacher probe (teacher + its own SearchCfg, guess pool = Hydrapple, `experiments/search_teacher/`) vs
     Hydrapple, 100 BO3: rollout 44% [35,54], turn depth 2 32% vs no search ~43% (n=258). No gain -> expert
     iteration not worth it; `patch_kit.py`/`gen_shard.py` kept but parked. Search is now negative 3 times.
   - Why Chi-Yu fails: none of the 15 public PPO decks has Chi-Yu (id 31) -> teacher never trained with it, its
     Chi-Yu play is a guess and the student copies it. Rule: deck edits only with cards the teacher knows.
   - Idea (not built, ~+2 max: Crustle ~6% of ladder x 32 pp): hybrid bot, chiyu deck, lad model by default,
     switch to chiyu model once opp shows Crustle/Dwebble; bench vs lad 2x600. Risk: lad model with Chi-Yu in hand.
   - Decided 2026-12-10: no BC on a higher-rated Dragapult player's ladder replays (no Dragapult beats Hydrapple,
     top players are mostly the public model, data tiny, imitation is not the bottleneck).
2. **Next session (planned in a few days):** pull and analyse recent ladder matches (throttled, watch disk), then
   decide: Hydrapple matchup (44% of games, lad ~38-41) vs hybrid Crustle bot.
3. Keep `student2_lad` on the ladder (active slots: lad + teammate's ei_r1). Re-check `tools/ladder_check.py 59537119`.
4. Assignment 2 report (due 2026-12-30) from `docs/assignment2_worklog.md` (incl. honest-framing section).
- Nothing committed yet (ask before committing).

## How to run (local)
- Pipeline: `~/.venvs/torchcuda/bin/python build/kaggle_kit2/student/run_pipeline.py --kit build/kaggle_kit2 --out
  experiments/student2_local/run --workers 14` (rebuild kit: `bash tools/make_kaggle_dataset2.sh`). Project
  `.venv` torch is CPU-only; `~/.venvs/torchcuda` has torch cu128 for the RTX 5070 Ti.
- Bot from a model: copy `kaggle/student2/{featurizer,policy_np,decide,tracker}.py`, `cards.npz`,
  `bots/student2/main.py`, the `student.npz` and `bots/ppo_meta/ppo_dragapult/deck.csv` into `bots/<name>/`.
- Submission: `python tools/build_submission.py --bot bots/<name>` → `submissions/<name>.tar.gz`.

## Gotchas
- RAM: pipeline final train loads all shards (~22 GB peak at 12 shards / 3.65M samples). With a browser etc. the
  30 GB machine froze (2026-12-08 02:29, kswapd warning before). Check `free -g` before final/large trains.
- Lid close = suspend → CUDA context dies, training hangs forever in cudaStreamSynchronize (100% CPU, 0% GPU, no log).
  Run long GPU jobs under `systemd-inhibit --what=sleep:handle-lid-switch ...`.
- Thermal (restarted 2026-12-10 01:35 after reboot): Arif wants 70–80°C and one heavy job (CPU or GPU) at a time. Root controller
  `~/.local/bin/thermal-cap.sh` (log /tmp/thermal-cap.log) moves CPU max freq 1.5–3.8 GHz to keep Tctl 73–79°C;
  GPU clocks locked ≤1500 MHz (`nvidia-smi -lgc 210,1500`, undo `-rgc`). All reset on reboot.
- The pipeline's auto `final/` bundle often picks an old round. Always use `model_final`. Round evals now use the 7 eval opponents.
- `replays/` (old full replays) deleted 2026-12-07 (69 GB); only small `replays/ladder_*/` indexes now. Notebooks use `data/analysis_matches.csv` and
  `data/master_replays.csv`. A replay is ~9 MB.
- `pgrep/pkill -f pattern` in a Bash call also matches the calling shell: use `[x]yz` patterns.
- `tools/bench.py` now pins 1 BLAS thread per worker (else ~10x slower). Mirror matches need a copied bot dir
  (same dir loaded twice shares globals), e.g. `experiments/teacher_copy/ppo_dragapult_t`.
- `experiments/` is gitignored; durable results go to `docs/` or `results/`.
- Outcome-trained value models make search passive; outcome RL degrades the policy at this data scale.
