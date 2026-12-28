# Canopy

This is the experimental Mega Kangaskhan / Teal Mask Ogerpon agent. [Gale](../gale) is the Mega Lopunny candidate. The two agents share the PPO runtime, tracker and action guard. Only Canopy uses the replay-trained adapter.

## Reproduce the experiment

Follow the runtime setup in [Gale](../gale). To run Canopy, use the included adapter. Training is optional. These commands use a Kaggle client with access to the competition and write the retrained adapter to a separate path.

```sh
python3 tools/canopy_collect.py
python3 tools/canopy_extract.py
python3 tools/canopy_train.py --threads 5 --epochs 10 --out build/canopy/retrained.npz
python3 tools/canopy_bench.py --bots base bots/canopy/adapter.npz:1:1 build/canopy/retrained.npz:1:1 --matches 12 --workers 4 --out build/canopy/compare.json
python3 tools/build_submission.py --bot bots/canopy --stage build/canopy/package
```

The collector reuses an existing local `replays/canopy/matches.json`. A fresh collection samples each pilot’s available public history, which changes over time. The original run included additional cached matches from the leaderboard investigation. Keep each manifest with its matching replay and feature caches. The adapter specification in the benchmark is `path:strength:use_tactics`.

## December 18 experiment

The 368 public best-of-three replays provided 383 player histories from five pilots using the same list. The extractor used only the acting seat’s information and paired decisions with the next step’s recorded action. The training split excluded the newest day and every match involving opposing submission 59798330. A 960 → 192 → 96 → 1 network adjusted the frozen PPO option scores using 57,935 decisions. The best validation cross-entropy was 0.9602 at epoch six.

The adapter improved agreement with 13,279 held-out decisions from 59.2% to 65.3%. It performed poorly in the arena, winning only one of twelve matches against each of Alakazam and Lopunny. Recent-opponent weighting fell from 37.0% for the base PPO on this deck to 26.0% for the adapter with tactics. Strong-team weighting fell from 50.6% to 38.4%. This build stayed local.

The final-prize search considers direct attacks and short setup lines. It assumes tails on optional coin flips and resolves prize selection before checking for victory. It follows a line only while the real options match the simulated options.
