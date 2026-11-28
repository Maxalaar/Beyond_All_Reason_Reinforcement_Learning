# Observation version 3 and the alliance architecture

Decided with the user on 2026-11-28. Drawing: [proposed_architecture.pdf](proposed_architecture.pdf); the current
architecture: [architecture.pdf](architecture.pdf). From the simplest to the most complicated. Each step: tests, the ONNX
export checked, a short check in the engine, one commit.

| # | Step | Where | Now | Then |
|---|---|---|---|---|
| 1 | is_vital — **done** (environment 1b623e9) | environment | nothing: the commander is guessed from its chassis | `is_vital` in the chassis: 1 when its alliance loses once it has none left (a commander, with `commander_death_ends_game`), 0 otherwise |
| 2 | Team indicator — **done** (environment a0582df) | environment | `allyteam_id_normalized` in the state (0 for the ally alliance, k/M for the k-th enemy alliance) | removed: the lists per alliance tell it |
| 3 | Counts — **done** (environment 60c6dce) | environment | none: the attention is a weighted mean, 1 or 100 identical entities give the same token | one key per alliance, `<alliance>_counts` of shape (3,): numbers of units, of buildings, of vital units alive, normalized, taken before any truncation (the mask's sum would give the truncated count). It enters the alliance summary's MLP only |
| 4 | Renaming — **done with step 5** (environment 00ae0bb) | environment, module, tests | `self_*`, `ally_*`, `enemy_*` (actor); `allyteam0_*`, `allyteamT_*` (critic) | `actor_self_*`, `actor_ally_alliance_*`, `actor_enemy_alliance_1_*` … `_M_*`, and `critic_ally_alliance_*`, `critic_enemy_alliance_1_*` … `_M_*` (the actor's and the critic's lists differ, hence the prefixes; `context`, `command_mask`, `terrain` shared). Observation versions 1 and 2 keep their names: the exported checkpoints still play |
| 5 | Enemy lists of the actor — **done with step 4** (environment 00ae0bb) | environment | one list of units and one of buildings, every enemy alliance mixed | a pair of lists per enemy alliance, M slots (`maximum_enemy_alliances`, default the game's), the empty slots masked; truncation unchanged (the nearest to the unit) |
| 6 | Critic observation | environment | from the unit's point of view: the unit in row 0, positions relative to it, lists sorted by distance to it, truncated to the nearest when a maximum is set | without observer: absolute positions; a maximum per list (memory) and, when a list overflows, the vital units always kept and the others drawn at random; the counts of step 3 taken before the draw; one draw per alliance and per time step |
| 7 | Actor | module | one aggregation per category, K tokens each; 3 + 4K tokens at level 3, told apart by their content only | one alliance summary per alliance: K queries per category made from t_self, an attention over the units and one over the buildings, then MLP(unit tokens, building tokens, counts) → one token; ally weights apart, one module shared by every enemy alliance. Level 3: M + 4 tokens (self, ally alliance, enemy alliances 1 to M, context, terrain), each plus a learned role embedding, the empty enemy slots masked |
| 8 | Critic architecture | module | one aggregation module per alliance number (enemy alliances not interchangeable), one CLS and one value head per alliance, only the agents' trained | the actor's structure with learned queries, one CLS in place of t_self, one value head |
| 9 | Critic call | module, RLlib | once per unit (36 calls per time step in the combined arms scenarios), from each unit's point of view | once per alliance and per time step, the value copied to every unit of the alliance; RLlib asks one value per agent row, so the rows must be grouped by episode, time step and alliance |

After the nine steps: observation version 3 frozen by a test (as versions 1 and 2); every training restarts from
scratch, the current checkpoints keep playing from their ONNX with versions 1 and 2.
