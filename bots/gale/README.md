# Gale

Gale plays Mega Lopunny ex and Mega Froslass ex. It uses the public PPO model from our earlier Kassadin submission (58161343, originally Team Unown Gradiant’s policy) and the 60 cards observed for submission 58957556. The search and action guard are in this repo. The [Canopy experiment](../canopy) uses a separate deck and learned adapter.

Before attacking or passing, Gale checks available attacks in the competition simulator. It tests short sequences including retreating into Mega Lopunny, playing Boss’s Orders, evolving and attaching energy. It checks actual damage from Gale Thrust and Spiky Hopper, so switching into the Active Spot can change the choice. It gives priority to the last prize and then to larger prize swings. Ties favor the policy. Search stops after 48 steps or six choices in a line. The real board and legal actions must still match before it follows a saved line.

Hidden cards for simulation are guesses from the tracker and a generic opponent pool. The search avoids planning through draws or attacks with their own coin flips. It does not search the opponent’s response. On a forced choice of opposing target, it suggests only the target and returns control to the policy.

## Build and test

Run from the repository root with the competition SDK in `vendor/cg`, PyTorch and NumPy. The Kaggle download requires access to the team’s submission. Pass the actual downloaded archive path if the CLI renames it. Skip the download if the verified runtime is already present.

```sh
kaggle competitions submission-download 58161343 -p build/canopy
python3 tools/canopy_setup.py build/canopy/kassadin.tar.gz
python3 tools/check_deck.py bots/gale/deck.csv --engine
make test
python3 tools/build_submission.py --bot bots/gale --stage build/canopy/gale_package
python3 tools/canopy_bench.py --bots gale lopunny lad --matches 12 --workers 6 --out build/canopy/bench.json
```

The setup script checks the SHA-256 hashes of the PPO weights and two static tables. The builder packages those, the vendored simulator, the shared policy code and the entry point. Credentials, replays and training features stay out of the archive.

## Reading the benchmark

Each match is best of three. The first-choice seat alternates, and every player has its own tracker. The engine shuffles independently on each run. LAD runs its own policy. The other nine opponents use the same frozen PPO policy with the different lists in [decks/canopy](../../decks/canopy). The opposing deck IDs and weighting tables are in [canopy_bench.py](../../tools/canopy_bench.py). These proxies cannot reproduce the original pilots.

The recent mix renormalizes the covered decks from 182 of LAD’s 200 sampled December 12–18 matches, splitting Dragapult among three variants. The high mix represents the top 16 deck families plus two strong secondary entries. Both summaries reweight the same games. A draw is half a win. Small matchup samples make the estimates noisy, and neither percentage is a Kaggle rating.

## December 18, 2026 results

Gale won **74 of 120 matches** and 168 of 278 individual rounds, going 39/60 with the opening choice in round one and 35/60 with that choice reversed. The search changed 254 selections. The run recorded zero invalid moves, fallback exceptions, retries or search errors.

| Opposing list | Gale wins out of 12 | LAD wins out of 10 |
|---|---:|---:|
| Alakazam | 11 | 8 |
| Banette | 12 | 10 |
| Dragapult / Blaziken | 9 | 6 |
| Mega Excadrill | 11 | 10 |
| Hydrapple | 4 | 2 |
| Mega Kangaskhan | 10 | 4 |
| Student2 LAD | 7 | 7 |
| Mega Lopunny | 5 | 3 |
| Mega Lucario | 1 | 2 |
| Petit Canard Dragapult | 4 | 2 |

The five-opponent pilot screen tested Alakazam, Blaziken, Kangaskhan, LAD and Lopunny. The base Lopunny list went 27–13, Petit Canard Dragapult 25–15 and Lucario 24–16. This screening sample is separate from the ten-opponent runs.

One initial plain Lopunny control match against Alakazam hit the local 5,000-step limit. That run was discarded. The updated benchmark saves rows before reporting any failed matches and excludes them from win rates. A failed run exits nonzero.

| Agent | BO3 record | Recent mix | High mix |
|---|---:|---:|---:|
| Student2 LAD | 54–46 | 53.4% | 53.9% |
| Base PPO with Kangaskhan | 49–51 | 37.0% | 50.6% |
| Canopy with adapter | 48–72 | 26.0% | 38.4% |
| Base PPO with Lopunny, fresh run | 51–29 | 59.9% | 79.2% |
| Gale | 74–46 | 60.7% | 73.1% |

Both Lopunny agents outperformed LAD on these samples. Gale had the highest recent-mix result and a clean run over 120 matches. The control did better on the high mix. With only 8–12 matches per opponent the results leave the value of adding search uncertain. Most of the improvement could come from the deck and base policy.

[Submitted archive 60072217](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground/submissions?submissionId=60072217) was `submissions/gale.tar.gz`, SHA-256 `20b8173fa667c9b1d95f9265802cddfaf8aead03b33a8b565ba1a96abc721740`. Repacking can change timestamps and therefore the checksum.
