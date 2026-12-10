## Project background
Pokemon TCG AI bot (Python 3.12, numpy, torch for training only). A strong "teacher" agent (a PPO bundle wrapped in
`kaggle/student2/ppo_agents.py`) labels decisions; we distill it into our own network (BC + DAgger). Version 1 lives in
`kaggle/student/` (READ-ONLY reference, do not edit). Its featurizer hid per-Pokemon state, so it plateaued. Version 2 goes
in `kaggle/student2/` (some v1 files were copied there as a starting point). Modules are imported flat
(`import featurizer as F`) with the directory on sys.path; keep the v1 try/except package-or-flat import pattern.
Engine SDK: `vendor/cg` (observation schema in `vendor/cg/api.py`; observations are plain dicts with the same field names).
Game loop: `tools/arena.py` (`play_game`, `play_match`). `.venv/bin/python` is the interpreter.
Do NOT read or copy code from `bots/ppo_meta/**/ptcg` (third-party; this network must be our own code). Importing it at
runtime through `ppo_agents.py` is fine.

## Fixed interfaces (both agents rely on these exactly)
`tracker.py` (numpy/stdlib only)
- `class Tracker(deck: list[int])`: `.reset()`, `.update(obs)`; must be called once for EVERY observation of our seat, before
  featurize. `update` resets itself when `obs["select"] is None`/`current is None`, when `current["round"]` changes (the key
  may be absent), or when `current["turn"]` goes backwards. It never raises.
- `.my_unseen: dict[card_id,count]` = deck list minus all own visible cards (hand, active/bench Pokemon with energyCards/tools/
  preEvolution, discard, own stadium, face-up prizes, own cards in `current.looking`, and `select.effect` if it is ours and its
  serial is visible nowhere else), never negative.
- `.my_prizes: dict|None` = exact face-down prize cards, learned when `select.deck` shows the full own deck (length equals
  own deckCount) and the count matches the face-down prizes; updated from logs when prizes are taken; None if unknown.
- `.opp_hand: dict[serial, card_id]` opponent hand cards revealed by MOVE_CARD logs, removed when that serial leaves the hand
  (MOVE_CARD, PLAY, ATTACH, EVOLVE logs).
- `.my_last_attack`, `.opp_last_attack` attack ids (0 if none), `.my_supporter`/`.opp_supporter` last supporter card id played.

`featurizer.py` (numpy only; MUST NOT import `cg`; static card data comes from `cards.npz` next to the file)
- Constants `MAX_OPTIONS=64`, `STOP_SLOT=64`, `MAX_PK=18`, `MAX_CD=100`, `VOCAB_CARDS=1500`, `VOCAB_ATTACKS=1800`,
  `G_DIM`, `PK_F`, `OP_F`.
- `featurize(obs, picked: list[int], stop_ok: bool, tracker) -> dict` with variable-length arrays:
  - `g` float32[G_DIM]; `ctx` int16[8] = select type, select context, effect card, contextCard, stadium card, my_last_attack,
    opp_last_attack, opp_supporter
  - `pk_i` int16[P,4] = card id, zone (1 my active, 2 my bench, 3 opp active, 4 opp bench), tool1, tool2; `pk_f` float32[P,PK_F]
  - `cd_i` int16[C,3] = card id, zone, copies. Zones 5 my hand, 6 my discard, 7 opp discard, 8 select.deck, 9 looking,
    10 my unseen (excluding known prizes), 11 my known prizes, 12 opp known hand. One row per distinct (zone, card).
  - `op_i` int16[N,6] = option type, card id, attack id, ptr1, ptr2, rep. ptr = 1 + token index (tokens are the pk rows followed
    by the cd rows; 0 = none): ptr1 is the card/Pokemon the option refers to, ptr2 the in-play target (ATTACH/EVOLVE).
    `rep` = index of the first not-yet-picked option strategically identical to this one (same type/card/zone/owner for
    hand, deck, discard, prize and looking cards and same remaining fields; options on in-play Pokemon are never merged across
    different Pokemon). A picked option has rep = its own index.
  - `op_f` float32[N,OP_F]; `mask` bool[N+1]: option i legal iff rep[i]==i and i not picked; last entry = stop_ok.
  - N = min(len(options), MAX_OPTIONS).
  Never raises: malformed input returns minimal valid arrays.
- `class_target(feat, probs65) -> float32[N+1]`: sums teacher probabilities over each rep class onto its representative, STOP
  (index 64) to the last position, renormalised.
- `FLAT_KEYS`: per-sample arrays stored in shards. Shard npz layout: `n_pk,n_cd,n_op` int16[S]; `g` float16[S,G_DIM];
  `ctx` int16[S,8]; `pk_i,pk_f(float16),cd_i,op_i,op_f(float16)` concatenated over samples; `op_mask` bool concatenated (N per
  sample), `op_target` float32 concatenated (N per sample); `stop_ok` bool[S], `stop_target` float32[S];
  `won` int8[S]; `game` int32[S]; scalar `beta`.
- `pack(feats, targets) -> dict` builds exactly those feature/target arrays (not won/game/beta), also for empty input.
- `concat(list_of_packed) -> dict` concatenates packed dicts (including won/game if present).

`batching.py` (torch)
- `class FlatData(list_of_shard_paths, device)`: loads and concatenates shards onto `device`; `len()`, `.game`, `.won` (numpy),
  `.batch(idx) -> dict` pads to the batch maximum entirely with vectorised gathers on `device`.
- `collate(feats, device="cpu") -> dict` the same padded batch for a list of `featurize` outputs.
- Batch dict: `g, ctx, pk_i, pk_f, pk_mask, cd_i, cd_mask, op_i, op_f, mask[B,Nmax+1]` and, from FlatData,
  `target[B,Nmax+1]`, `won[B]`. STOP is always the LAST column. Pointers are remapped so they stay correct after padding.

`policy_net.py`: `StudentNet(d=192, layers=3, heads=6, ffn=512, card_dim=64)`; `forward(batch) -> (logits[B,Nmax+1] with -1e9 on
 illegal slots (safe under float16 autocast: compute in float32 for masking), value_logit[B])`; `.ctor` dict; `export_numpy(model, path)`.
`policy_np.py` (numpy only): `NumpyPolicy(path)`, `.logits(feat) -> float32[N+1]`, `.value(feat) -> float`.
`decide.py`: `decide(policy, obs, tracker, temp=0.0, rng=None) -> list[int]`; caller has ALREADY called `tracker.update(obs)`.

## Machine rules
The PC is busy with other work: prefix every python run with `nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`,
use at most 2 worker processes, CPU only (`CUDA_VISIBLE_DEVICES=`), and keep each test run under 3 minutes. No new dependencies. No git commands that change state.
Code and comments in English. Write all the code yourself. Do not start other agents or opencode processes.
