## Goal
Write the model side of student v2: tracker, featurizer, batching, torch transformer, numpy inference, decision rule.

## Your files (touch nothing else)
`kaggle/student2/{tracker,featurizer,batching,policy_net,policy_np,decide,make_cards}.py`, `kaggle/student2/cards.npz`,
`kaggle/student2/tests/test_model.py`.

## Details
- `make_cards.py`: run once locally, reads `cg.api.all_card_data()/all_attack()` and writes `cards.npz`: static float features per card
  (hp, stage, ex/mega/tera/ace flags, prize value, retreat, one-hot card type, energy type, weakness, resistance, has skill),
  up to 4 attack ids per card, per-attack damage and 12-type energy cost. Generate the file.
- Pokemon token floats: hp fraction, hp, max hp, damage, energy total and per type, tool count, evolution depth, appearThisTurn, is_active,
  5 status flags, per attack (4): affordable now, damage incl. weakness x2 / resistance -30 vs the opposing active, missing energy,
  can KO the opposing active; retreat affordable; opposing active can KO this Pokemon now / with one more energy; prize value.
  Energy type 10 is a wildcard and type 11 covers psychic(5)/darkness(7); cost type 0 is colorless.
- Globals: prizes, deck/hand/bench counts, turn, turn parity, first player flag, per-turn flags, min/max/remaining counts, picks so far,
  stop_ok, remainDamageCounter, remainEnergyCost, opponent unknown hand count, prizes-known flag.
- Network: token = card embedding (learned id embedding + linear of static features) + attached tools + zone embedding + floats
  -> d; a readout token; globals+ctx embedding added to every token; pre-LN transformer blocks with scaled_dot_product_attention and
  padding masks; option query from option type embedding, the trunk outputs at ptr1/ptr2, card and attack embeddings, op_f; then ONE
  block in which the option queries (plus a learned STOP query) attend to each other with the same pre-LN block and the options mask
  (so options are compared jointly); score MLP on [query, readout, query*readout]. Value head on the readout. ReLU activations,
  LayerNorm eps 1e-5. The static card table is a buffer exported in the npz weights.
- numpy forward must match torch within 1e-3 on logits and take < 10 ms per decision on one thread.
- `decide.py`: keep v1 semantics (forced answers, sequential picks with STOP, IS_FIRST context 41 forced to YES, always legal).

## Done when
`tests/test_model.py` (pytest) passes: featurize over several complete real games (arena with random agents, two different decks, both seats) without
hitting the exception fallback; rep/mask invariants; pack/concat/FlatData.batch equals collate; padded-batch logits equal single-sample
logits; torch/numpy parity; tracker unseen count equals deckCount + face-down prizes in >= 99% of main-phase decisions;
decide always legal; timing printed. Reply with a short summary.
