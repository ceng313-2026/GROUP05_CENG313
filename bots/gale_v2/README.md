# Gale v2

Gale v2 keeps the [original list and public PPO checkpoint](../gale/README.md). The changes are decision rules and simulator search. There are no additional learned weights. The [investigation](../../docs/gale_v2_investigation.md) explains which replays motivated them.

- **Final prizes.** Before a draw, retreat or key Supporter, the bot looks for terminal wins in a bounded search. It resolves the last prize prompt before accepting a line. The search is limited to 32 expansions and six choices. It rechecks the board and legal options before continuing a saved sequence.
- **Froslass.** Against a visible Water-powered Froslass, Gale can skip drawing with a benched Dudunsparce. With a threatened active Pokémon, a legal retreat and an eligible powered Buneary, it uses Hilda to find a known Lopunny, declines extra Energy, then evolves and switches. It also checks whether spending one spare attachment before taking prizes would protect an active or benched Mega against 50 damage per card. The bot does not predict every opposing switch or evolution.
- **Early disruption.** During turns two through five the bot can search for a Boss’s Orders knockout on a lone Drilbur, Riolu or Beldum. It checks for a prize prompt before committing to that sequence.
- **Other decisions.** The v1 attack planner, rejection guard, overage reserve and tracker remain in use.

## Build

Use the repository root with the SDK in `vendor/cg` and the checkpoint restored using the [Gale setup instructions](../gale/README.md). The builder bundles the v1 helper, runtime and static tables. Replays stay outside the archive.

```sh
python3 tools/check_deck.py bots/gale_v2/deck.csv --engine
make test
python3 tools/build_submission.py --bot bots/gale_v2 --stage build/gale_v2/package
```

The artifact is `submissions/gale_v2.tar.gz`. Rebuilding can change gzip timestamps.

## Replay regression tests

Use the two public Kaggle replays from the investigation. The checker also accepts `r<episode>.gz` files in the same directory. The replay test in the suite skips missing fixtures on a fresh checkout.

```sh
kaggle competitions replay 131079654 -p replays/gale_v2
kaggle competitions replay 131109769 -p replays/gale_v2
python3 tools/gale_replay.py --samples 20 --v1
```

The checker restores each player's observation history up to the decision. It plays to the end of that turn in the simulator with sampled unseen cards. Only the starting decision carries the original live search input. Later prompts in the simulation have no nested search input. These are decision tests, not full games.

| Starting position | Outcome for v2 |
|---|---|
| 131079654, round 1, step 76 | 20/20 left a full-health Lopunny, five cards in hand, and 80 HP on the opponent after dealing 230. |
| 131109769, round 2, step 326 | 20/20 played Boss’s Orders, attacked with Froslass and took the last two prizes. V1 won the round immediately in 0/20. |

## Arena

```sh
python3 tools/canopy_bench.py --bots gale gale_v2 \
  --opps petit blaziken double_froslass lopunny alakazam lucario fast_excadrill festival \
  --matches 12 --workers 6 --out build/gale_v2/compare.json
```

The Gale mix covers 101 of the first 113 public opponents, counted by match. It separates two-Froslass Lopunny from the other variants. The local pilots approximate deck lists. The fast Excadrill pilot prioritizes Precious Trolley, Beldum, Genesect, Metang, and loading five Energy onto Excadrill. The benchmark reports Metal Maker uses by global turn four and rounds with a powered Maximum Drilling by turn six.

Use `gale_v2:no_hand`, `gale_v2:no_finish` or `gale_v2:no_target` as benchmark bot names to turn off one feature at a time. The packaged entry point enables all three. The optional `gale_v2:extra_bunny` experiment trades excess Dunsparce for a second Buneary during Fan Call against a visible Dragapult line.

### Development runs

The first v2 implementation went 37–59. A second version narrowed the Fan Call change, preserved additional draw options and added the early knockout search. It went 34–62. The packaged version restores v1 opening behavior and restricts draw changes to the Hilda sequence. All three use the same deck and checkpoint.

I also screened three changes to the original deck against Petit Canard, the two-Froslass mirror, fast Excadrill and Lucario. These short tests used the first implementation with the Fan Call change disabled. Each matchup had six scheduled matches per variant. The benchmark accepts a deck override such as `gale_v2::path/to/list.csv`.

| Replacement | Match record |
|---|---:|
| One Buneary and Lopunny pair replaced by Snorunt and Froslass | 7–16, one excluded |
| Enriching Energy replaced by Legacy Energy | 6–18 |
| Enriching Energy replaced by Hero’s Cape | 6–18 |

One experimental two-Froslass match against the two-Froslass proxy reached the local arena’s 5,000-step limit. The benchmark flagged it and excluded it. These results did not justify replacing the original cards.


### Packaged candidate versus Gale v1

Each entry played 12 independently shuffled best-of-three matches against each of the following local pilots, alternating the first choice in round one. The same v1 control run was used for all three v2 comparisons. These are exploratory results with considerable sampling noise.

| Opponent | V1 BO3 wins | Packaged v2 BO3 wins |
|---|---:|---:|
| Dragapult, Petit Canard list | 9 | 6 |
| Dragapult / Blaziken | 8 | 11 |
| Two-Froslass Lopunny | 6 | 2 |
| Original Lopunny | 4 | 1 |
| Alakazam | 11 | 12 |
| Lucario | 1 | 2 |
| Fast Excadrill | 2 | 2 |
| Festival Lead | 6 | 6 |
| **Total** | **47/96** | **42/96** |
| **Gale mix** | **57.3%** | **45.8%** |

The packaged candidate won 110 of 239 individual rounds versus 117 of 232 for v1. It recorded no exceptions, retries, invalid matches or search errors. It found 47 winning sequences in the early search, including positions the base policy might also win. It changed an early opposing switch target once and used a verified early Boss sequence once. Neither hand-management rule changed a selection in this sample. The two regression positions verify individual decisions. The reduced hand-management rule has little measured coverage, and the matchup results do not show an overall improvement. Keep v1 as the active reference.

Across the packaged candidate’s 30 rounds facing fast Excadrill the opponent used Metal Maker 35 times by turn four and fired a five-Energy Maximum Drilling by turn six in 17 rounds. The original proxy did so in zero of 27 rounds in the investigation. Timing still differs from the small live sample.

The 20.34 MiB archive was tested after extraction with both dictionary and typed observations, without a module file path. SHA-256 of this build is `c991d551a10afdd2460dadcaab69be900cbe3a0aabc1022146785f6c5972f570`. Local raw runs are in `build/gale_v2/` under `v1.json`, `v2.json`, `revised.json`, `cards.json` and `release.json`.
