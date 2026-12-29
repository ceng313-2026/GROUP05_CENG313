# Gale v2 investigation

**19 December 2026 · [Gale 60072217](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground/submissions?submissionId=60072217) · target 1200**

I would keep the 60 cards for the first policy experiment. Protect against Mega Froslass, check for the last prizes before using a Supporter, and fix the Excadrill benchmark before comparing deck changes. The strongest evidence for a decision change is in the Lopunny matchup. Lucario and Excadrill are the biggest persistent weaknesses.

## What changed

The replay sample ends at 07:56:46 UTC. At collection Gale was rated 974.6, ranked 177th, with 61–52 across 99 opposing submissions. All 113 public matches completed. A subsequent check showed 969.9 after another loss. The following tables use the fixed sample and exclude validation.

| Opponent | First 59 BO3 | Next 54 BO3 | Total BO3 | Rounds |
|---|---:|---:|---:|---:|
| Dragapult including Blaziken | 9–7 | 11–4 | 20–11 | 46–36 |
| Mega Lopunny | 11–6 | 3–9 | 14–15 | 32–38 |
| Alakazam | 5–2 | 7–3 | 12–5 | 26–15 |
| Mega Lucario | 0–3 | 0–6 | 0–9 | 2–18 |
| Mega Excadrill | 0–4 | 0–2 | 0–6 | 0–12 |
| Festival Lead | 3–1 | 1–4 | 4–5 | 10–10 |
| Remaining lists | 7–1 | 4–0 | 11–1 | 23–4 |
| **Total** | **35–24** | **26–28** | **61–52** | **139–133** |

Lopunny, Lucario and Excadrill account for 30 of 52 losses. Results against Lopunny explain much of the recent drop in wins. These are small samples with different opponents. The match records do not determine how many rating points any change would earn. The lowest remaining overage seen in Gale’s decisions was 573 seconds. There is no evidence of time pressure driving the losses.

## First policy experiment

**Avoid giving Froslass a free knockout.** Resentful Refrain deals 50 damage per card in our hand. Seven cards expose a full-health 330 HP Lopunny or 310 HP Froslass. In Lopunny matches, opponents took three prizes in a single selection after this attack 27 times. In 15 cases the targeted Pokémon differed from our active Pokémon at the preceding attack or pass. Check exposed bench targets as well. In 22 of the 29 matches the opposing deck carried two Mega Froslass compared with our one.

- In episode **131079654**, round 1, turn 6, step 76, Gale used Dudunsparce’s Run Away Draw before Hilda. It finished with eight cards and attacked for 230. The opponent healed, attached Water and hit our full-health Lopunny for 400, taking three prizes.
- I branched the same position in the simulator. Skip the draw, use Hilda for Lopunny, decline the optional Energy, evolve, attach Mist Energy, retreat and attack. All 20 sampled hidden states produced the same 230 damage with **five cards left**. Repeating the recorded response would deal 250, leaving 80 HP. The opponent could choose another response. The test establishes a safer attack, without establishing who would win.
- Score each line using the hand after drawing, healing, searching and taking prizes. Prefer a safer line when it preserves the same knockout or attack. Use the actual remaining HP of exposed targets. Avoid a universal six-card cap, especially against unrelated decks.

**Check for a win before committing a Supporter.** [Gale’s planner](../bots/gale/gale.py#L61) normally waits for an attack or pass, or an opposing target selection. In **131109769**, round 2, turn 11, step 326, Gale used Wally’s Compassion. Boss’s Orders on the 100 HP benched Dragapult ex followed by Resentful Refrain against a two-card hand took the final two prizes in five of five simulated branches. Gale lost the round but won the match. Run a short finish check before healing, drawing or retreating when the last prizes are reachable.

I screened 1,157 eligible main decisions in 78 of 133 lost rounds, using the existing planner’s bounded actions and resolving prize prompts in the engine. That was the only missed immediate win found. The screen omitted many longer lines, draws, coin flips and attacks outside the planner. Deeper generic search has weaker evidence than earlier checks.

**Test two Buneary in selected openings.** Against Dragapult, Gale won 17/22 rounds with two Buneary in play by the end of its first turn and 29/60 otherwise. In Lopunny mirrors it won 8/18 versus 24/52. An extra Buneary costs a bench slot and may displace a Dunsparce. Test the preference only when the draw engine is established and the matchup is visible. Strong starting hands could explain the association.

## Fix the benchmark before changing the deck

Three Excadrill matches against **two distinct submissions** used exactly the [local 60 cards](../decks/canopy/excadrill.csv). I ran another 12 BO3 against the unmodified local PPO pilot. Gale won all 12. Live Gale lost all three exact-list matches.

| Behavior on that list | Live opponents, 6 rounds | Local PPO, 27 rounds |
|---|---:|---:|
| Metal Maker ability uses by global turn 4 | 11 | 1 |
| Rounds with a five-or-more-Energy Maximum Drilling by turn 6 | 6 | 0 |

Maximum Drilling at five Energy does 330 damage, exactly Lopunny’s full HP. Train or script the opponent’s early Beldum, Metang and Metal Maker sequence and verify its attack timing before counting wins. Test early targeted knockouts on lone Drilbur or Beldum before evolution. Froslass itself is weak to Metal.

Against Lucario, Lopunny is weak to Fighting. The 1299.5-rated same-list pilot **58957556** went 1–78 against a single strong Lucario submission, **59048722**, in its latest 1,000 returned matches. This is a difficult matchup even for a strong pilot. Gale shared just one opposing submission with that pilot in the returned histories. I reviewed 69 comparison replays with the exact same player deck, including 18 versus that Lucario, 22 versus Dragapult, 12 versus Alakazam and 17 cached Kangaskhan games. Their aggregate results are not a paired benchmark.

## Test order

1. Keep Gale v1 frozen. Run the Froslass hand rule and pre-Supporter finish check separately, then together. Use the two replay positions above as regression tests. Count prizes conceded, round outcomes and BO3 wins.
2. Add the frequent two-Froslass mirror, Festival Lead and a verified fast Excadrill pilot. Keep separate recent and upper-ladder mixes. Alternate opening choice and use fresh opponents for confirmation. Check Dragapult and Alakazam for regressions.
3. Test deck changes one at a time. The simulator accepted **Legacy Energy for Enriching Energy**, **Hero’s Cape for Enriching Energy**, and **one Snorunt and Mega Froslass for one Buneary and Mega Lopunny**. These are legality checks only. Legacy can deny a prize once and provides Water. Cape lets a full-health Lopunny survive 330 but competes with Air Balloon. Both sacrifice a four-card draw. A second Froslass merits a mirror test and carries extra risk against Metal. Preserve the original list until a change wins a fresh comparison.

### Evidence

The [competition API](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground/leaderboard) supplied the public match histories, decks and replays. Decisions use the active seat’s observation and the following step’s action. Archetypes use the repository’s card rules with Blaziken and Crustle variants separated. Local CSVs are in the ignored results directory. The tables and examples above are self-contained.

- [Match records](../results/gale_v2_2026-12-19/matches.csv) and [round summaries](../results/gale_v2_2026-12-19/rounds.csv) include the comparison pilot. Filter by pilot 60072217 for Gale.
- [Mirror knockouts](../results/gale_v2_2026-12-19/mirror_knockouts.csv) includes only three-prize prompts, so knockouts with fewer prizes left are excluded.
- [Local Excadrill comparison](../results/gale_v2_2026-12-19/excadrill_proxy.csv) records each attack as turn, attack ID and attached Energy count.
