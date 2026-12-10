## Goal
Adapt the pipeline side of student v2 to the new interfaces and make it much faster. Another agent writes the model-side files at
the same time (tracker, featurizer, batching, policy_net, policy_np, decide); never edit those. Code against the interfaces above; if those files do not
exist yet when you want to test, wait with `sleep 60` up to 40 minutes while finishing your own code, then run the integration test.

## Your files (touch nothing else)
`kaggle/student2/{datagen,train,evaluate,run_pipeline,ppo_agents}.py`, `bots/student2/main.py`, `tools/make_kaggle_dataset2.sh`,
`kaggle/student2/tests/test_pipeline.py`.

## Details
- All entry points: set OMP_NUM_THREADS/OPENBLAS_NUM_THREADS/MKL_NUM_THREADS=1 in os.environ BEFORE numpy/torch is imported in worker
  processes (v1 lost a 5x speedup to BLAS oversubscription), while the GPU training process may use all cores.
- datagen: as v1 (teacher labels every decision of our seat, executes teacher with prob beta else student) but with one `Tracker` updated once per observation
  (including forced selects), `F.featurize(obs, picked, stop_ok, tracker)`, `F.class_target`, `F.pack`, and the new shard layout. Randomise which engine
  seat is ours (v1 always used seat 0) and handle winner accordingly. `ppo_agents.Teacher._teacher_target_probs` must use slot layout i -> i, STOP -> 64 without depending on other featurizer constants.
  Write shards atomically (tmp + rename). Fail the stage loudly if more than 5% of games error out.
- train: FlatData on GPU, all random-access batching on GPU, AMP float16 with GradScaler on cuda, AdamW(lr, weight_decay 0.01), 3% linear
  warmup then cosine to 0 per step, grad clip 1.0, soft cross-entropy + 0.25 * value BCE; keep an EMA (0.999) of weights and evaluate/export the EMA; 5% validation split by game,
  deterministic by hash of game id so a game never moves between train and val across rounds; best epoch by val top1. Same output files as v1 (student.pt with state_dict+ctor,
  student.npz, metrics.json, with history and additionally `val_kl` = CE minus teacher entropy). If GPU memory is short, fall back to keeping flat data on CPU.
- evaluate: one `Tracker` per match, reset per game through its own logic; keep the v1 report format.
- run_pipeline: same resume/stage design as v1 (artefacts decide what runs; --resume-from; --quick; progress.md; summary.json; final/ + final.zip). Changes: args --d 192 --layers 3 instead of
  --hidden; `--round0-games 6000 --dagger-rounds 6 --dagger-games 2400 --betas 0.3,0.0 --epochs0 8 --epochs 4 --batch 1024 --lr 6e-4`; each round warm-starts from the previous model;
  after the last round (or when the time limit nears, reserving 2.0 h) run a final `model_final` training stage from the last model on ALL shards (`--final-epochs 8`), evaluate it like a round,
  and then `final/` bundles whichever of the final model and the rounds evaluated best. When the final eval is done, always build the bundle. Datagen opponents: every `decks/opp_*.csv`; evaluation
  opponents only the 7 v1 ones (alakazam dragapult mega_kangaskhan lucario festival_lead garchomp grimmsnarl) so results stay comparable.
  Print a progress line with elapsed hours per stage. `final/` must contain student.npz, cards.npz, tracker.py, featurizer.py, policy_np.py, decide.py, main.py, deck.csv, README.txt.
- `bots/student2/main.py`: like `bots/student/main.py` but with a module-level Tracker updated on every call and a `reset()` function defined BEFORE `agent` (agent must be last).
- `tools/make_kaggle_dataset2.sh`: copy of `tools/make_kaggle_dataset.sh` using `kaggle/student2`, `bots/student2/main.py`, output `build/kaggle_kit2`, dataset id `arifdayi/transformew-student-kit2`,
  title "TransforMew student kit2", all decks under `bots/ppo_meta/ppo_*` as opponents except mega_excadrill, and include cards.npz. Never run it with `--upload`.

## Done when
`bash tools/make_kaggle_dataset2.sh` builds the kit, and from that kit `python build/kaggle_kit2/student/run_pipeline.py --kit build/kaggle_kit2 --out <tmpdir> --quick --workers 2` finishes end to end on CPU with
exit code 0 and a working final.zip; a bot folder made from `final/` loads via `tools/arena.py` `load_bot` and plays a full game; rerunning the same command skips finished stages. Reply with a short summary.
