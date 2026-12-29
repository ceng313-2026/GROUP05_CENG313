# Gale v3 after 79 public matches

21 December 2026, Istanbul. The sample ends at 21:04 UTC on 20 December. [Gale v3](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground/submissions?submissionId=60169224) was rated 777.9 and [v1](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground/submissions?submissionId=60072217) was rated 937.8 at collection. Both were active.

## The field changed

| First 79 public BO3s, ordered by completion | V1 | V3 |
|---|---:|---:|
| Match record | 44–35 | 43–36 |
| Median current opposing entry rating | 967.6 | 784.1 |
| Matches with a current opposing rating | 74 | 79 |
| Hydrapple | 1–0 | 11–27 |
| Lopunny | 11–11 | 1–1 |
| Excadrill | 0–5 | 0–0 |

The two samples share zero opposing submission IDs. Current scores can differ from the scores at match time. In the period from v3’s first completed match through collection, v1 faced Hydrapple twice in 26 matches. This makes an across-the-board change in the field an unlikely explanation. Neither a rating comparison nor raw match records isolate the effect of the policy change.

The [release benchmark](../bots/gale_v3/README.md) omitted Hydrapple. It covered 210 of 233 early v1 opponents but only 28 of 79 v3 opponents by deck family. Only two of v3’s 79 opposing decks contained any of the cards that activate the learned specialist and opponent-response search. Both were Lopunny mirrors. The early finish check remains available against all opponents.

## Where the losses came from

| Opponent | V3 BO3 record |
|---|---:|
| Hydrapple | 11–27 |
| Alakazam | 11–1 |
| Mega Kangaskhan | 8–0 |
| Mega Lucario | 3–4 |
| Dragapult | 5–1 |
| Other lists combined | 5–3 |

The bot went 32–9 outside Hydrapple. All 79 replays completed normally, covering 194 rounds. At least 577.8 seconds of overage remained at every observed decision. The data show no indication of time exhaustion.

Hydrapple appeared across 36 opposing submissions. In 34 of the 38 matches the opponent used exactly [the local Hydrapple list](../decks/canopy/hydrapple.csv). Gale won 11 of those 34. Syrup Storm was the last opposing attack in 50 of the 59 round losses against Hydrapple. In rounds with Syrup Storm by global turn four Gale went 8–24, versus 30–35 otherwise. Early attacks are associated with strong starts, so this comparison alone cannot show how to counter them.

The stronger same-list Lopunny submission 58957556 was rated 1,310 at collection. Its 1,000 cached public matches included a 16–50 record against Hydrapple, including 5–31 against 59391461. The latter entry was rated 1,423.9 at collection. Different opponent strengths and repeated matches against one expert limit this comparison.

## Next experiment

Test Dragapult against both the Hydrapple-heavy field and the earlier Gale mix. Phantom Dive can place four of its six damage counters on an undamaged 40 HP Applin and still put two on another benched Pokémon. Measure the payoff from removing an evolution target before it becomes Hydrapple and from breaking the Chikorita line before Meganium doubles Grass Energy. A matchup-specific test cannot establish a 1,200 rating.

The read-only Kaggle API snapshot is summarized locally in `results/gale_v3_2026-12-21/first79.csv`. The results directory and replays are ignored by git. The deck check uses the opening deck lists from completed replays. Win and loss counts use public rewards. The timing check uses only Gale’s active observations.

## Local check against Hydrapple

The first screen used 14 BO3s per candidate. The follow-up used fresh independent shuffles with first choice alternating. Both runs used the same Hydrapple list and a generic PPO pilot. The local pilot is an approximation of live opponents.

| Candidate | Screen | Follow-up |
|---|---:|---:|
| Submitted v3 | 5–9 | 5–27 |
| V3 specialist throughout with search | — | 4–28 |
| Petit Canard Dragapult list with generic PPO | 8–6 | 20–12 |
| Blaziken variant with generic PPO | 5–9 | — |
| Lucario with generic PPO | 6–8 | — |

The always-on specialist completed 59 reply comparisons and changed zero proposals. All 152 BO3s were valid. The follow-up supports testing the plain Dragapult list more widely. It gives little reason to turn on the existing specialist against Hydrapple. The competition pilots behind these public deck lists have their own policies.

```sh
python3 tools/canopy_bench.py --bots gale_v3 petit blaziken lucario --opps hydrapple --workers 5 --matches 14 --out build/gale_post/hydra.json
python3 tools/canopy_bench.py --bots gale_v3:1:search petit gale_v3 --opps hydrapple --workers 5 --matches 32 --out build/gale_post/confirm.json
```
