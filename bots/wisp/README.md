# Wisp

**[Wisp Plain #60216374](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground/submissions?submissionId=60216374)** passed Kaggle validation on 21 December 2026. The [plain pilot](../wisp_plain/main.py) was submitted as `submissions/wisp_plain.tar.gz`. The custom tactical build, `submissions/wisp.tar.gz`, remains local. Both use identical cards. The plain pilot had the best results on all three weighted fields.

## Results on 21 December 2026

| BO3 wins | Plain | Full tactics | Moltres | Selective tactics |
|---|---:|---:|---:|---:|
| Hydrapple | 42 | 39 | 48 | 29 |
| Alakazam | 71 | 67 | 58 | 62 |
| Mega Kangaskhan | 45 | 41 | 46 | 41 |
| Mega Lucario | 49 | 54 | 42 | 43 |
| Dragapult | 51 | 37 | 25 | 38 |
| Two-Froslass Lopunny | 44 | 46 | 40 | 48 |
| Festival Lead | 66 | 68 | 67 | 81 |
| Dragapult / Blaziken | 55 | 52 | 41 | 53 |
| Lopunny | 41 | 37 | 34 | 46 |
| Fast Excadrill | 16 | 23 | 24 | 23 |
| Banette | 87 | 89 | 86 | 88 |
| **Total out of 1,012** | **567** | **553** | **511** | **552** |
| V3 opening field | 53.04% | 49.56% | 51.10% | 42.30% |
| V1 field | 58.06% | 55.03% | 46.67% | 55.14% |
| Upper field | 57.37% | 54.59% | 51.93% | 53.38% |

Each matchup had 92 matches per candidate. In a separate 92 BO3s each against Gale v3, Plain went 54–38 and Selective went 45–47. All 4,232 matches in these comparisons were valid. There were no bot exceptions, retries or search errors. Exploratory screens are excluded.

Selective trailed Plain by 1.48 percentage points with equal weighting. The 95% bootstrap interval ranges from −5.53 to +2.47 points. Under the Hydrapple-heavy opening mix it trailed by 10.74 points, with an interval from −18.48 to −2.94. The earlier 20–12 Hydrapple screen for Plain was optimistic. The larger run gave 42–50, so that matchup remains a problem.

Selective completed 435 of 439 forecasts. In 162 cases the simulated reply favored retaining the pilot’s choice. It found 404 winning lines, including some the base pilot would also have played. The full build changed 13,755 individual counter choices, compared with 2,147 for Selective. The match data do not isolate any one rule's effect.

All 49 tests passed and both extracted archives played three isolated rounds each. SHA-256 for Plain is `fb251dcd643582aeaedbf59c473b0f224ebb5a20cc0c50969f84cdf27b69118c`. SHA-256 for Selective is `d69188a46ae5e5add436343f0f15d5f8818bb52abba740c7bdc9cdfb2522a177`. Repacking changes archive metadata and can change the checksum.

## Design

Wisp plays Dragapult ex using the 60-card Petit Canard list observed in public submission 57699225. The base model is the same pinned public PPO as [Gale](../gale/README.md). The original player's decision policy is unknown. The local tactical build adds a counter planner, a search for immediate attacks and a simulation of the prize race. No files are uploaded by the build or test commands below.

## How it plays

* **Phantom Dive** deals 200 to the active Pokémon and can put six damage counters on the bench. The engine requests one counter at a time. The planner uses a small dynamic program to distribute the remaining counters over legal targets. It scores prizes, the loss of an evolution line and follow-up damage thresholds. It accounts for Battle Cage, Mist Energy, several innate protections, and healing by Hydrapple. The protection list is approximate. The simulator resolves the actual effects when checking a sequence.
* **Boss’s Orders** can turn a two-hit knockout into an immediate prize. Wisp compares the current attack with legal bench targets, including the resulting counter distribution. It checks a final prize selection in the engine before claiming a win. Its saved moves expire if the turn, player, board, hand order or legal choices change.
* **Opponent response** is sampled once per round at an eligible decision. Opponent profiles come from [public deck lists](../../decks/canopy). The bot uses only revealed cards, visible board state and its own information tracker to estimate the hidden zones, then plays both lines on the same sampled deal. With isolated trackers, the PPO plays the reply and Wisp’s following turn. Search stops on a terminal result, after the next turn, on timeout or at 66 decisions per line. The simulation approximates the opponent and future draws. An engine-confirmed immediate win has priority.
* **Alternate attacks** are checked when the pilot would pass or choose a weaker attack. The selective version tries up to 28 preparation steps across a search tree of evolutions, attachments, retreats and promotions. It requires a prize or a win from the resulting Dive. It also redirects Munkidori’s Adrena-Brain for an immediate knockout.
* **Moltres experiment** is available with [an alternate deck](../../decks/wisp/ember.csv). Two Moltres and one extra Fire Energy replace Chi-Yu and two Crushing Hammers. A short simulator search verifies the knockouts. Moltres can take out a 210 HP Teal Mask Ogerpon ex with Fighting Wings for one Fire Energy. This version struggled in Dragapult mirrors.

## Reproduction

Restore the competition simulator under `vendor/cg` and the pinned assets as described in [Gale’s setup instructions](../gale/README.md). The local package builder verifies the source weights and includes the public opponent profiles. The isolated check loads the generated archive from a temporary directory with no module file path, checks the entry point and plays three full rounds using dictionary and typed observations.

```sh
python3 tools/check_deck.py bots/wisp/deck.csv --engine
make test
python3 tools/build_submission.py --bot bots/wisp --stage build/wisp/package
python3 tools/build_submission.py --bot bots/wisp_plain --stage build/wisp/plain
python3 -E -P tools/wisp_check.py
python3 -E -P tools/wisp_check.py --plain
```

The benchmark labels are `petit` for the unmodified pilot, `wisp:full` for aggressive planning, `wisp:balanced:decks/wisp/ember.csv` for the alternate list and `wisp:selective` for conservative planning. The full variant replaces speculative counter choices even without an immediate knockout. The selective variant generally preserves the original pilot’s placement unless the target is protected or another placement can take a prize. It also requires a completed reply simulation before spending a discretionary Boss for a projected advantage. The full variant has a 1.8 second forecast budget. The selective and Moltres variants use 3.5 seconds. Completion rates depend on machine load.

```sh
opponents="hydrapple alakazam petit lucario kangaskhan double_froslass blaziken lopunny fast_excadrill festival banette"
python3 tools/canopy_bench.py --bots petit --opps $opponents --matches 92 --workers 6 --out build/wisp/base.json
python3 tools/canopy_bench.py --bots wisp:full --opps $opponents --matches 92 --workers 5 --out build/wisp/release.json
python3 tools/canopy_bench.py --bots wisp:balanced:decks/wisp/ember.csv --opps $opponents --matches 92 --workers 6 --out build/wisp/ember.json
python3 tools/canopy_bench.py --bots wisp:selective --opps $opponents --matches 92 --workers 5 --out build/wisp/final.json
python3 tools/wisp_compare.py build/wisp/base.json build/wisp/final.json
python3 tools/canopy_bench.py --bots wisp:selective petit --opps gale_v3 --matches 92 --workers 3 --out build/wisp/gale.json
```

Most local opponents use a common PPO model. The fast Excadrill proxy has additional setup rules. The first-choice seat alternates and the engine shuffles each match independently. Opponent names describe the deck, not a reproduction of a Kaggle player. The reported win rates cannot predict a Kaggle rating. Results use the first 79 public matches from Gale v3 (74 covered), the first 233 from Gale v1 (210 covered), and the older Canopy sample of strong entries, substituting the fast Excadrill pilot. The comparison script bootstraps independent matches within opposing decks. This describes sampling uncertainty only. Reusing the control for several experiments and imperfect opponent models add uncertainty.
