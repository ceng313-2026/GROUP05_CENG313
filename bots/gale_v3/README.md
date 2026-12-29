# Gale v3

Gale v3 keeps Gale’s 60-card Mega Lopunny and Mega Froslass list. It uses a specialist version of the public PPO model, an engine check for immediate wins, and a comparison of two possible moves after an opponent reply. The target is 1,200 on Kaggle. The local simulator measures match wins and cannot assign a Kaggle rating.

## Policy and search

We trained the final transformer block’s feed-forward network, its normalization, the move scoring layers and a separate head that estimates the chance of winning the round. The attention layers and card embeddings stay frozen. The training code saves their outputs for legal moves to make training practical on CPU. At inference, the bot loads the fine-tuned layers over the pinned checkpoint in memory. The board and tracking history come from the acting player’s observations.

Gale v3 retains v1’s attack planner and v2’s earlier search for a verified win. It opens with the original PPO and switches to the specialist for the rest of a round when the opponent reveals the Lopunny, Froslass, Excadrill or Metang line, or Genesect ex. It also uses the narrow Hilda pivot and spare attachment rules against a powered Froslass. Against a revealed Dragapult line, Fan Call can trade a third Dunsparce for a second Buneary.

Once per specialist round from turn four, when either player has at most three prizes left, the bot can compare two plausible choices on a main action or switch. For each of two sampled hidden deals it plays both moves, simulates the opponent using the original PPO, then checks the actual result or evaluates its own next turn. Samples use public deck profiles, visible cards, known cards in hand or deck, and our tracked remaining cards. Inconsistent zone counts discard stale knowledge of that zone. Both deals must favor the alternative, with an average advantage over 20 percentage points. A two-second limit and a 46-step horizon bound the comparison. Unfinished comparisons leave the policy choice in place.

## Data and checkpoint choice

The 20 December 2026 sample contains 1,000 public best-of-three matches from submission 58957556 and 120 from 59965914. Both played exactly this list. Each training label is the acting pilot’s next choice, including optional stops. The extractor skips forced moves and the opening turn-order prompt. Round outcomes are inferred from the change in match wins and the final reward. There is no training on the opponent’s private observations.

We reserved each player’s newest 5% of matches for testing and the next 5% for validation. A single 2,707-decision test episode exceeded the 600-decision limit and was excluded. The resulting partitions have 1,008 training matches with 186,451 decisions, 56 validation matches with 11,203 decisions and 55 test matches with 10,325 decisions. Metrics below count decisions. Repeated positions within a match are correlated.

| Sample and policy | Move agreement | Main action agreement | Cross-entropy | Round Brier score |
|---|---:|---:|---:|---:|
| Validation, original | 57.32% | 51.32% | 1.166 | 0.182 |
| Validation, v3 | 64.47% | 59.37% | 0.948 | 0.178 |
| Test, original | 56.17% | 50.37% | 1.217 | 0.148 |
| Test, v3 | 62.92% | 58.03% | 0.995 | 0.129 |

The third epoch gave the best move agreement and the first epoch gave the best value head on validation. The released weights combine those two selections. Cross-entropy uses a temperature of five for both models. The Brier score is mean squared error of round-win probability, where lower is better. Agreement with a strong pilot does not establish playing strength.

## Reproduction

The simulator, restored PPO runtime and replays stay local. Restore the runtime following [Canopy](../canopy/README.md). The authenticated Kaggle client can collect a new sample. Available matches change over time. Keep the two local manifests under `replays/gale_v3` for a fixed sample. Start with clean feature and choice caches if the sample or encoder changes.

```sh
python3 tools/gale_collect.py
python3 tools/gale_extract.py --pilots 58957556 59965914
python3 tools/gale_features.py --threads 3
python3 tools/gale_train.py --threads 5
python3 tools/gale_train.py --combine bots/gale_v3/policy.npz
python3 tools/gale_train.py --test bots/gale_v3/policy.npz
make test
python3 tools/gale_replay.py --v3 --samples 20
python3 tools/build_submission.py --bot bots/gale_v3 --stage build/gale_v3/package
```

The optional replay check requires episodes 131079654 and 131109769 under `replays/gale_v2`. The bot took the winning Boss’s Orders line in all 20 trials of 131109769. In all 20 trials of 131079654, the Hilda pivot left five cards in hand, a full-health Lopunny and 80 HP on the opposing active. This avoids the recorded knockout, though other replies are possible.

Local benchmarks use independent shuffles and alternate the seat with first choice. The opponent bots approximate the listed decks. Use `gale_v3:1:search` to run the specialist throughout and `gale_v3:1:plain` to run the specialist without opponent simulation. Both modes omit the matchup rules.

```sh
opponents="petit blaziken double_froslass lopunny alakazam lucario fast_excadrill festival"
python3 tools/canopy_bench.py --bots gale --opps $opponents --matches 126 --workers 5 --out build/gale_v3/base.json
python3 tools/canopy_bench.py --bots gale_v3 --opps $opponents --matches 126 --workers 6 --out build/gale_v3/adapt.json
python3 tools/gale_compare.py build/gale_v3/base.json build/gale_v3/adapt.json
```

The benchmark writes all outcomes before reporting invalid matches with a nonzero exit. Inspect the exclusions before comparing. The comparison resamples whole best-of-three matches within each opposing deck and excludes invalid games.

## Benchmark and submission, 20 December 2026

The first specialist-only candidate gained wins against fast Excadrill but lost ground against Dragapult. We retained v1 as the default, selected the specialist from public observations, and restored two narrowly targeted setup and hand-management changes. The final build played a fresh set of matches. Both comparisons use the same v1 baseline.

| Opponent | V1 | Specialist throughout | Submitted v3 |
|---|---:|---:|---:|
| Dragapult, Petit Canard | 56/126 | 46/126 | 58/126 |
| Dragapult / Blaziken | 83/126 | 85/126 | 78/126 |
| Two-Froslass Lopunny | 48/126 | 51/126 | 50/126 |
| Original Lopunny | 52/126 | 49/124 | 59/126 |
| Alakazam | 109/123 | 109/125 | 110/123 |
| Lucario | 9/126 | 7/126 | 12/126 |
| Fast Excadrill | 11/126 | 33/126 | 23/126 |
| Festival Lead | 60/126 | 56/126 | 61/126 |
| **Valid matches** | **428/1,005** | **436/1,005** | **451/1,005** |
| **Original Gale mix** | **46.39%** | **45.29%** | **48.26%** |
| **20 December mix** | **50.40%** | **49.57%** | **52.20%** |

The original mix covers 101 of the first 113 Gale opponents. The updated mix covers 210 of the first 233. The comparison weights each deck’s win rate by its observed frequency among the covered opponents. The estimated gain on the original mix is 1.87 percentage points, with a 95% stratified bootstrap interval from −2.63 to +6.38 points. The updated estimate is +1.80 points, with an interval from −2.59 to +6.15. These estimates are uncertain. The repeated use of the v1 control and selection after the first comparison are additional limitations.

Each run had three matches reach the arena’s 5,000-step limit. All three exclusions were against Alakazam for the control and submitted version. The first specialist build had one against Alakazam and two against Lopunny. The final build had zero exceptions, retries or search errors in the valid matches. It used the specialist in 911 of 2,448 rounds, finished 740 of 821 reply comparisons and changed its proposal 20 times. The Hilda pivot triggered three times. The search and pivot therefore have limited coverage. The combined benchmark cannot isolate their effect.

[Submission 60169224](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground/submissions?submissionId=60169224) was uploaded at 13:53 UTC. The 23.35 MiB package passed a three-round isolated check with dictionary and typed observations, and all 35 repository tests passed. The archive SHA-256 is `f3d633fcac5acbcc11eb73be2c8665d6e3d60d6df0e58fdea11a8e99f1c5ec83`.
