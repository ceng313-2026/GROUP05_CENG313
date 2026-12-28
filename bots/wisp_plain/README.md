# Wisp Plain

[Submission 60216374](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground/submissions?submissionId=60216374) is the **public PPO reference** for the [Wisp experiments](../wisp/README.md). The 60 cards are the Petit Canard Dragapult ex list observed in submission 57699225. The original player's strategy is unknown.

The [entry point](main.py) uses [Canopy](../canopy/canopy_policy.py) with the [public policy](https://www.kaggle.com/code/yinghualengyue/ptcg-strong-agent-build), greedy selection and the existing preference to go first. The wrapper converts typed observations, resets the tracker, checks selections and handles rejections and low remaining time. It loads no adapter or Gale specialist and sets `tactics=False`. No Wisp counter planner, attack search or opponent simulation runs here.

Follow [Gale's setup instructions](../gale/README.md) to restore the runtime. From the repository root, build and check the reference with the following commands.

```sh
python3 tools/build_submission.py --bot bots/wisp_plain --stage build/wisp/plain
python3 -E -P tools/wisp_check.py --plain
```

In `tools/canopy_bench.py` the equivalent agent is `petit`. The [matchup table](../../docs/assignment2/tables/yunus_bo3.csv) records the results. Run `python3 tools/yunus_results.py` to regenerate it from the original local benchmark logs. The logs, public checkpoint and simulator are excluded from Git.
