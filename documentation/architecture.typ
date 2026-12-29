// The architecture of BeyondAllReasonModule, in one document:
//   - since 2026-11-28 (observation version 3, the critic called once per alliance by Maxalaar_Reinforcement_Learning's
//     group_critic; rear-spawn self-play version_4): actor, level 1 (EntityEncoder), level 2 (alliance summary),
//     critic, then what changed;
//   - from 2026-11-08 to 2026-11-28 (observation versions 1 and 2; rear-spawn self-play version_2 and version_3), whose
//     policies still play from their exported ONNX. Version_0 and version_1 (until 2026-11-08) had learned queries in
//     place of the queries from the unit's token, the rest as this.
// Sizes of configurations/rear_spawn_self_play_ppo.py.
//
// Compile:       typst compile documentation/architecture.typ
// Live preview:  typst watch documentation/architecture.typ   (recompiles on every save; open the PDF beside it)
// To move a box, change its coordinates (x, y): the arrows follow, as they join boxes by name.

#import "diagram_style.typ": *
#show: diagram-document

#let enemy-colour = rgb("#c0392b")
#let ally-colour = rgb("#2c6fbb")

// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
= Actor since 2026-11-28 (observation version 3)

Changes from the current actor in *bold* on the boxes. #text(fill: ally-colour)[*Blue border*]: the *ally alliance*,
the unit's own (without the unit itself). #text(fill: enemy-colour)[*Red border*]: an *enemy alliance $m$*, one of the
$M$ others; a slot without units is masked. Units and buildings stay two separate lists, each with its own attention,
until the alliance summary makes one token of them (next page). $K$ = queries per category (1 now), $d = 64$.

#fit(diagram(
  spacing: (5mm, 9mm),
  edge-stroke: 0.6pt,
  mark-scale: 70%,

  // Columns: 0 self, 1 ally alliance, 2 enemy alliance 1, 3 the others, 4 enemy alliance M, 5 context, 6 terrain,
  // 7 the level labels.
  box-node((0, 0), [*self*\ chassis (*+ is_vital*),\ state, weapons], <self-input>, input-colour, width: 3.2cm),
  box-node((1, 0), [*ally alliance*\ 2 lists: units | buildings\ *+ counts* (3 numbers)\ #shape[(ally_alliance_units, …)]], <ally-input>, input-colour, stroke: 1.2pt + ally-colour, width: 3.4cm),
  box-node((2, 0), [*enemy alliance 1*\ 2 lists: units | buildings\ *+ counts* (3 numbers)\ #shape[(enemy_alliance_1_units, …)]], <enemy-1-input>, input-colour, stroke: 1.2pt + enemy-colour, width: 3.6cm),
  node((3, 0), text(size: 14pt)[…]),
  box-node((4, 0), [*enemy alliance $M$*\ 2 lists: units | buildings\ *+ counts* (3 numbers)], <enemy-m-input>, input-colour, stroke: 1.2pt + enemy-colour, width: 3.4cm),
  box-node((5, 0), [*context*\ game features], <context-input>, input-colour, width: 2.4cm),
  box-node((6, 0), [*terrain*\ $H times W times 4$], <terrain-input>, input-colour, width: 2.4cm),

  // Level 1: unchanged, one EntityEncoder for every entity
  box-node((0, 1), [EntityEncoder], <self-encoder>, level1-colour),
  box-node((1, 1), [EntityEncoder], <ally-encoder>, level1-colour),
  box-node((2, 1), [EntityEncoder], <enemy-1-encoder>, level1-colour),
  box-node((4, 1), [EntityEncoder], <enemy-m-encoder>, level1-colour),
  node(
    enclose: (<self-encoder>, <enemy-m-encoder>),
    stroke: (paint: rgb("#3c8a3c"), dash: "dotted"), corner-radius: 5pt, inset: 4pt,
  ),
  node((7, 1), text(fill: rgb("#3c8a3c"))[*Level 1*\ unchanged: one\ encoder, shared\ weights]),
  edge(<self-input>, <self-encoder>, "->"),
  edge(<ally-input>, <ally-encoder>, "->"),
  edge(<enemy-1-input>, <enemy-1-encoder>, "->"),
  edge(<enemy-m-input>, <enemy-m-encoder>, "->"),

  token-node((0, 2), [$t_"self"$ #shape[$(B, d)$]], <self-token>),
  token-node((1, 2), [unit tokens |\ building tokens], <ally-tokens>),
  token-node((2, 2), [unit tokens |\ building tokens], <enemy-1-tokens>),
  token-node((4, 2), [unit tokens |\ building tokens], <enemy-m-tokens>),
  edge(<self-encoder>, <self-token>, "->"),
  edge(<ally-encoder>, <ally-tokens>, "->"),
  edge(<enemy-1-encoder>, <enemy-1-tokens>, "->"),
  edge(<enemy-m-encoder>, <enemy-m-tokens>, "->"),

  // Level 2: the queries from t_self, then one alliance summary per alliance (detail: next page)
  box-node((0, 3), [query MLPs\ #shape[4 MLPs, $K$ queries per category:\ ally units, ally buildings,\ enemy units, enemy buildings\ (the enemy ones shared by\ every enemy alliance)]], <query-mlp>, level2-colour),
  edge(<self-token>, <query-mlp>, "->"),

  box-node((1, 4), [*alliance summary*\ ally weights], <ally-summary>, level2-colour, stroke: 1.2pt + ally-colour),
  box-node((2, 4), [*alliance summary*\ enemy weights], <enemy-1-summary>, level2-colour, stroke: 1.2pt + enemy-colour),
  box-node((4, 4), [*alliance summary*\ enemy weights], <enemy-m-summary>, level2-colour, stroke: 1.2pt + enemy-colour),
  node(
    enclose: (<enemy-1-summary>, <enemy-m-summary>),
    stroke: (paint: enemy-colour, dash: "dotted"), corner-radius: 5pt, inset: 4pt,
  ),
  node((3, 4.6), text(size: 7.5pt)[*one single module*, applied to each enemy alliance in turn (like the EntityEncoder to each entity)]),
  node((7, 4), text(fill: rgb("#c07a10"))[*Level 2*\ one token per alliance\ (detail: next page)]),

  edge(<query-mlp>, (0.7, 3), (0.7, 4), "->", stroke: rgb("#c07a10"), snap-to: (auto, <ally-summary>)),
  edge((0.7, 3), (1.7, 3), (1.7, 4), "->", stroke: rgb("#c07a10"), snap-to: (auto, <enemy-1-summary>)),
  edge((1.7, 3), (3.85, 3), (3.85, 4), "->", stroke: rgb("#c07a10"), snap-to: (auto, <enemy-m-summary>)),
  node((2.6, 2.75), text(size: 7pt, fill: rgb("#c07a10"))[queries]),
  edge(<ally-tokens>, <ally-summary>, "->", crossing: true),
  // The counts skip level 1: straight from the observation to the alliance summary.
  edge((1.2, 0), (1.2, 4), "-->", snap-to: (<ally-input>, <ally-summary>), stroke: luma(110), [counts], label-side: left, label-size: 7pt, label-pos: 0.62),
  edge((2.12, 0), (2.12, 4), "-->", snap-to: (<enemy-1-input>, <enemy-1-summary>), stroke: luma(110)),
  edge((4.2, 0), (4.2, 4), "-->", snap-to: (<enemy-m-input>, <enemy-m-summary>), stroke: luma(110)),
  edge(<enemy-1-tokens>, <enemy-1-summary>, "->", crossing: true),
  edge(<enemy-m-tokens>, <enemy-m-summary>, "->", crossing: true),

  box-node((5, 2), [MLP], <context-mlp>, level1-colour),
  box-node((6, 2), [CNN 16, 32, 32\ + Linear], <terrain-cnn>, level1-colour),
  edge(<context-input>, <context-mlp>, "->"),
  edge(<terrain-input>, <terrain-cnn>, "->"),

  // Level 3
  node(
    enclose: ((0, 5), (6, 5)), name: <sequence>, fill: token-colour, stroke: 0.6pt, corner-radius: 3pt,
    span(height: 4.2em)[
      sequence of $M + 4$ tokens, *each plus a learned role embedding* (self, ally alliance, enemy alliance, context, terrain)\
      #shape[$[ t_"self" | "ally alliance" | "enemy alliance"_1 | … | "enemy alliance"_M | "context" | "terrain" ]$]\
      #shape[*the empty enemy alliance slots are masked* (not zero tokens)]
    ],
  ),
  edge(<self-token>, (-0.62, 2), (-0.62, 5), <sequence>, "->", [position 0], label-pos: 0.5, label-side: right, label-size: 7pt),
  edge(<ally-summary>, (1, 5), "->", snap-to: (auto, <sequence>)),
  edge(<enemy-1-summary>, (2, 5), "->", snap-to: (auto, <sequence>)),
  edge(<enemy-m-summary>, (4, 5), "->", snap-to: (auto, <sequence>)),
  edge(<context-mlp>, (5, 5), "->", snap-to: (auto, <sequence>)),
  edge(<terrain-cnn>, (6, 5), "->", snap-to: (auto, <sequence>)),

  node(
    enclose: ((1, 6), (5, 6)), name: <transformer>, fill: level3-colour, stroke: 0.6pt, corner-radius: 3pt,
    span[Transformer encoder: self-attention between all the tokens\ #shape[unchanged]],
  ),
  node((7, 6), text(fill: rgb("#6a4a9a"))[*Level 3*]),
  edge((3, 5), (3, 6), "->", snap-to: (<sequence>, <transformer>)),
  node(
    enclose: ((1, 7), (5, 7)), name: <embedding>, fill: token-colour,
    stroke: (paint: luma(120), dash: "dashed", thickness: 0.5pt), corner-radius: 8pt,
    span[read position 0: the unit's own token, after attention],
  ),
  edge((3, 6), (3, 7), "->", snap-to: (<transformer>, <embedding>)),
  node(
    enclose: ((2, 8), (4, 8)), name: <action-mlp>, fill: head-colour, stroke: 0.6pt, corner-radius: 3pt,
    span[action MLP; command: unchanged; target point (since 2026-12-09): a Beta per coordinate, $alpha, beta = 1 + "softplus" <= 1000$],
  ),
  edge((3, 7), (3, 8), "->", snap-to: (<embedding>, <action-mlp>)),
))

#pagebreak()
// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
= Level 1 in detail: EntityEncoder (one entity → one token)

The same module, with the same weights, encodes the unit itself and every entity of the four categories (the actor
has one, the critic its own).

#fit(diagram(
  spacing: (8mm, 9mm),
  edge-stroke: 0.6pt,
  mark-scale: 70%,

  box-node((0, 0), [chassis ∥ state\ #shape[static ∥ dynamic features]], <chassis-state>, input-colour),
  box-node((2.5, 0), [weapon slots\ #shape[$(W, n_"weapon")$, padded, masked]], <weapons>, input-colour),
  box-node((0, 1), [entity MLP #shape[$-> 64 -> d$]], <entity-mlp>, level1-colour),
  box-node((2.5, 1), [weapon MLP #shape[$-> 32 -> d$], each slot], <weapon-mlp>, level1-colour),
  token-node((0, 2), [entity query #shape[$(d)$]], <entity-query>),
  token-node((2.5, 2), [weapon tokens #shape[$(W, d)$]], <weapon-tokens>),
  box-node((1.25, 3), [attention: the entity query over its weapon tokens], <weapon-attention>, level1-colour),
  token-node((1.25, 4), [weapon context #shape[$(d)$]], <weapon-context>),
  box-node((0.6, 5), [Linear(entity query ∥ weapon context) #shape[$2d -> d$]], <output>, level1-colour),
  token-node((0.6, 6), [*entity token* #shape[$(d)$]], <entity-token>),

  edge(<chassis-state>, <entity-mlp>, "->"),
  edge(<weapons>, <weapon-mlp>, "->"),
  edge(<entity-mlp>, <entity-query>, "->"),
  edge(<weapon-mlp>, <weapon-tokens>, "->"),
  edge(<entity-query>, <weapon-attention>, "->", [query], label-size: 7pt),
  edge(<weapon-tokens>, <weapon-attention>, "->", [keys, values], label-size: 7pt, label-side: left),
  edge(<weapon-attention>, <weapon-context>, "->"),
  edge(<entity-query>, (0, 5), "->", stroke: luma(120), [skip], label-size: 7pt),
  edge(<weapon-context>, <output>, "->"),
  edge(<output>, <entity-token>, "->"),
))

#pagebreak()
// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
= Level 2 in detail: alliance summary (one alliance → one token)

Two weight sets: one for the ally alliance, one shared by every enemy alliance (in the actor and in the critic,
each its own). The queries come from $t_"self"$ in the actor, are learned vectors in the critic. The attention is a
weighted mean: it gives the same result for 1 or 100 identical entities, hence the counts, added here.

#fit(diagram(
  spacing: (8mm, 9mm),
  edge-stroke: 0.6pt,
  mark-scale: 70%,

  token-node((0, 0), [unit tokens #shape[$(N_"units", d)$, masked]], <unit-tokens>),
  box-node((1, 0), [queries\ #shape[from $t_"self"$ (actor) or learned (critic)]], <queries>, level2-colour),
  token-node((2, 0), [building tokens #shape[$(N_"buildings", d)$, masked]], <building-tokens>),
  box-node((3, 0), [*counts*\ #shape[number of units, of buildings,\ of vital units (alive)]], <counts>, input-colour),

  box-node((0, 1), [attention\ $K$ queries over the units], <unit-attention>, level2-colour),
  box-node((2, 1), [attention\ $K$ queries over the buildings], <building-attention>, level2-colour),
  edge(<unit-tokens>, <unit-attention>, "->", [keys, values], label-size: 7pt, label-side: left),
  edge(<building-tokens>, <building-attention>, "->"),
  edge(<queries>, <unit-attention>, "->", stroke: rgb("#c07a10")),
  edge(<queries>, <building-attention>, "->", stroke: rgb("#c07a10")),

  token-node((0, 2), [$K$ tokens #shape[$(K, d)$]], <unit-summary>),
  token-node((2, 2), [$K$ tokens #shape[$(K, d)$]], <building-summary>),
  edge(<unit-attention>, <unit-summary>, "->"),
  edge(<building-attention>, <building-summary>, "->"),

  box-node((1.5, 3), [*MLP*(units ∥ buildings ∥ counts) #shape[$2 K d + 3 -> d$]], <alliance-mlp>, level2-colour),
  edge(<unit-summary>, <alliance-mlp>, "->"),
  edge(<building-summary>, <alliance-mlp>, "->"),
  edge(<counts>, (3, 3), <alliance-mlp>, "->"),
  token-node((1.5, 4), [*alliance token* #shape[$(d)$]], <alliance-token>),
  edge(<alliance-mlp>, <alliance-token>, "->"),
))

#pagebreak()
// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
= Centralized critic since 2026-11-28 (training only)

The same structure as the actor, without an observing unit: positions absolute, a maximum per list (an overflowing list keeps its vital units and draws the others at random; the counts are taken before the draw),
learned queries, one learned CLS token in place of $t_"self"$. *Called once per alliance and per time step*, its value
copied to every unit of that alliance (now: once per unit, from the unit's point of view). One value head.

Since 2026-12-27 (factories version_6), two policies, the commander's and the one of every other unit: two actors of
the same architecture, each its own weights, and *one critic for both*, a module of its own (`BeyondAllReasonCritic`).
Every unit of an alliance, its commander too, gets the same advantage at a time step.

#fit(diagram(
  spacing: (5mm, 9mm),
  edge-stroke: 0.6pt,
  mark-scale: 70%,

  box-node((0, 0), [*CLS*\ learned token], <cls>, token-colour),
  box-node((1, 0), [*ally alliance*\ 2 lists: units | buildings\ *+ counts* (3 numbers)\ #shape[absolute positions]], <ally-input>, input-colour, stroke: 1.2pt + ally-colour, width: 3.4cm),
  box-node((2, 0), [*enemy alliance 1*\ 2 lists: units | buildings\ *+ counts* (3 numbers)], <enemy-1-input>, input-colour, stroke: 1.2pt + enemy-colour, width: 3.4cm),
  node((3, 0), text(size: 14pt)[…]),
  box-node((4, 0), [*enemy alliance $M$*\ 2 lists: units | buildings\ *+ counts* (3 numbers)], <enemy-m-input>, input-colour, stroke: 1.2pt + enemy-colour, width: 3.4cm),
  box-node((5, 0), [*context*], <context>, input-colour, width: 2.2cm),
  box-node((6, 0), [*terrain*], <terrain>, input-colour, width: 2.2cm),

  box-node((1, 1), [EntityEncoder], <ally-encoder>, level1-colour),
  box-node((2, 1), [EntityEncoder], <enemy-1-encoder>, level1-colour),
  box-node((4, 1), [EntityEncoder], <enemy-m-encoder>, level1-colour),
  node((7, 1), text(fill: rgb("#3c8a3c"))[*Level 1*\ the critic's\ own weights]),
  edge(<ally-input>, <ally-encoder>, "->"),
  edge(<enemy-1-input>, <enemy-1-encoder>, "->"),
  edge(<enemy-m-input>, <enemy-m-encoder>, "->"),

  box-node((1, 2), [alliance summary\ ally weights], <ally-summary>, level2-colour, stroke: 1.2pt + ally-colour),
  box-node((2, 2), [alliance summary\ enemy weights], <enemy-1-summary>, level2-colour, stroke: 1.2pt + enemy-colour),
  box-node((4, 2), [alliance summary\ enemy weights], <enemy-m-summary>, level2-colour, stroke: 1.2pt + enemy-colour),
  node(
    enclose: (<enemy-1-summary>, <enemy-m-summary>),
    stroke: (paint: enemy-colour, dash: "dotted"), corner-radius: 5pt, inset: 4pt,
  ),
  node((7, 2), text(fill: rgb("#c07a10"))[*Level 2*\ learned queries]),
  edge(<ally-encoder>, <ally-summary>, "->"),
  edge((1.2, 0), (1.2, 2), "-->", snap-to: (<ally-input>, <ally-summary>), stroke: luma(110), [counts], label-side: left, label-size: 7pt, label-pos: 0.62),
  edge((2.12, 0), (2.12, 2), "-->", snap-to: (<enemy-1-input>, <enemy-1-summary>), stroke: luma(110)),
  edge((4.2, 0), (4.2, 2), "-->", snap-to: (<enemy-m-input>, <enemy-m-summary>), stroke: luma(110)),
  edge(<enemy-1-encoder>, <enemy-1-summary>, "->"),
  edge(<enemy-m-encoder>, <enemy-m-summary>, "->"),
  box-node((5, 2), [MLP], <context-mlp>, level1-colour),
  box-node((6, 2), [CNN + Linear], <terrain-cnn>, level1-colour),
  edge(<context>, <context-mlp>, "->"),
  edge(<terrain>, <terrain-cnn>, "->"),

  node(
    enclose: ((0, 3), (6, 3)), name: <sequence>, fill: token-colour, stroke: 0.6pt, corner-radius: 3pt,
    span(height: 3.4em)[
      sequence of $M + 4$ tokens, each plus its role embedding, empty enemy slots masked\
      #shape[$[ "CLS" | "ally alliance" | "enemy alliance"_1 | … | "enemy alliance"_M | "context" | "terrain" ]$]
    ],
  ),
  edge(<cls>, (0, 3), "->", snap-to: (auto, <sequence>)),
  edge(<ally-summary>, (1, 3), "->", snap-to: (auto, <sequence>)),
  edge(<enemy-1-summary>, (2, 3), "->", snap-to: (auto, <sequence>)),
  edge(<enemy-m-summary>, (4, 3), "->", snap-to: (auto, <sequence>)),
  edge(<context-mlp>, (5, 3), "->", snap-to: (auto, <sequence>)),
  edge(<terrain-cnn>, (6, 3), "->", snap-to: (auto, <sequence>)),

  node(
    enclose: ((1, 4), (5, 4)), name: <transformer>, fill: level3-colour, stroke: 0.6pt, corner-radius: 3pt,
    span[Transformer encoder: self-attention between all the tokens],
  ),
  node((7, 4), text(fill: rgb("#6a4a9a"))[*Level 3*]),
  edge((3, 3), (3, 4), "->", snap-to: (<sequence>, <transformer>)),
  box-node((3, 5), [Linear on CLS → $V_"ally alliance"$\ #shape[copied to every unit of the alliance]], <value>, head-colour),
  edge((3, 4), <value>, "->", snap-to: (<transformer>, auto)),
))

#pagebreak()
// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
= Observation version 3: what changes

#v(4mm)
#table(
  columns: (auto, 1fr, 1fr),
  inset: 6pt,
  stroke: 0.5pt + luma(150),
  fill: (x, y) => if y == 0 { luma(235) },
  [*What*], [*Before (versions 1, 2)*], [*Version 3*],
  [Names], [ally_units, enemy_units (actor); `allyteam0_*`, `allyteamT_*` (critic)],
    [ally_alliance_units, ally_alliance_buildings, enemy_alliance_1_units … enemy_alliance_M_buildings, the same in
    the actor and the critic; versions 1 and 2 keep their names (the exported checkpoints still play)],
  [Enemy lists (actor)], [one list of units, one of buildings, every enemy alliance mixed],
    [one pair of lists per enemy alliance, $M$ slots, the empty ones masked],
  [Level 2], [one aggregation per category; $K$ tokens each into level 3],
    [one alliance summary per alliance (ally weights, shared enemy weights), one token each into level 3, with the
    counts],
  [Level 3], [$3 + 4K$ tokens, told apart by their content only],
    [$M + 4$ tokens, each with a learned role embedding; empty enemy slots masked],
  [Team indicator], [allyteam_id_normalized in the state (0 or $k slash M$)], [removed: the structure tells it],
  [is_vital], [none: the commander is guessed from its chassis],
    [is_vital in the chassis: 1 when its alliance loses once it has none left (a commander, with
    commander_death_ends_game)],
  [Counts], [none: the attention is a weighted mean], [units, buildings and vital units of each alliance, in its summary],
  [Critic call], [once per unit, from its point of view (row 0, relative positions, sorted by distance)],
    [once per alliance and per time step, without observer, value copied to its units],
  [Critic lists], [truncated to the nearest to the unit when a maximum is set], [a maximum per list; when it overflows, the vital units kept and the others drawn at random],
  [Critic heads], [one per alliance, only the agents' trained], [one],
)


#pagebreak()
// ═════════════════════════════════════════════════════════════════════════════════════════════════════════════════
// Before 2026-11-28 (observation versions 1 and 2)
// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
= Actor until 2026-11-28 (observation versions 1 and 2)

Every unit uses the same policy and sees the game from itself. $B$ = batch, $N$ = entities of a category (padded,
masked), $W$ = weapon slots, $K$ = queries per category (1 here), $d = 64$ at every level.\
Terms: *alliance* = the unit's own alliance (BAR's allyteam), *enemy alliances* = all the others. Code names in
parentheses. Every enemy alliance goes into the same two lists; only the state feature allyteam_id_normalized
(0 for the alliance, $k slash M$ for the $k$-th of $M$ enemy alliances) tells them apart.

#fit(diagram(
  spacing: (5mm, 9mm),
  edge-stroke: 0.6pt,
  mark-scale: 70%,

  // Inputs. Columns: 0 self, 1 to 4 the categories, 5 context, 6 terrain, 7 the level labels.
  box-node((0, 0), [*self*\ chassis, state, weapons], <self-input>, input-colour, width: 3cm),
  box-node((1, 0), [*alliance units*\ #shape[(ally_units)]], <ally-units-input>, input-colour, width: 3cm),
  box-node((2, 0), [*enemy units*\ #shape[every enemy alliance\ (enemy_units)]], <enemy-units-input>, input-colour, width: 3cm),
  box-node((3, 0), [*alliance buildings*\ #shape[(ally_buildings)]], <ally-buildings-input>, input-colour, width: 3cm),
  box-node((4, 0), [*enemy buildings*\ #shape[every enemy alliance\ (enemy_buildings)]], <enemy-buildings-input>, input-colour, width: 3cm),
  box-node((5, 0), [*context*\ game features], <context-input>, input-colour, width: 2.4cm),
  box-node((6, 0), [*terrain*\ $H times W times 4$], <terrain-input>, input-colour, width: 2.4cm),

  // Level 1: one EntityEncoder, the same weights for every entity of every category
  box-node((0, 1), [EntityEncoder], <self-encoder>, level1-colour),
  box-node((1, 1), [EntityEncoder], <ally-units-encoder>, level1-colour),
  box-node((2, 1), [EntityEncoder], <enemy-units-encoder>, level1-colour),
  box-node((3, 1), [EntityEncoder], <ally-buildings-encoder>, level1-colour),
  box-node((4, 1), [EntityEncoder], <enemy-buildings-encoder>, level1-colour),
  node(
    enclose: (<self-encoder>, <enemy-buildings-encoder>), name: <level1>,
    stroke: (paint: rgb("#3c8a3c"), dash: "dotted"), corner-radius: 5pt, inset: 4pt,
  ),
  node((7, 1), text(fill: rgb("#3c8a3c"))[*Level 1*\ one encoder,\ shared weights\ (detail: next page)]),

  edge(<self-input>, <self-encoder>, "->"),
  edge(<ally-units-input>, <ally-units-encoder>, "->"),
  edge(<enemy-units-input>, <enemy-units-encoder>, "->"),
  edge(<ally-buildings-input>, <ally-buildings-encoder>, "->"),
  edge(<enemy-buildings-input>, <enemy-buildings-encoder>, "->"),

  // Tokens out of level 1
  token-node((0, 2), [$t_"self"$ #shape[$(B, d)$]], <self-token>),
  token-node((1, 2), [tokens #shape[$(B, N, d)$]], <ally-units-tokens>),
  token-node((2, 2), [tokens #shape[$(B, N, d)$]], <enemy-units-tokens>),
  token-node((3, 2), [tokens #shape[$(B, N, d)$]], <ally-buildings-tokens>),
  token-node((4, 2), [tokens #shape[$(B, N, d)$]], <enemy-buildings-tokens>),
  edge(<self-encoder>, <self-token>, "->"),
  edge(<ally-units-encoder>, <ally-units-tokens>, "->"),
  edge(<enemy-units-encoder>, <enemy-units-tokens>, "->"),
  edge(<ally-buildings-encoder>, <ally-buildings-tokens>, "->"),
  edge(<enemy-buildings-encoder>, <enemy-buildings-tokens>, "->"),

  // Level 2: the queries, made from t_self (since 2026-11-08), carried to the 4 attentions by one horizontal line
  box-node((0, 3), [query MLPs\ #shape[$d -> 64 -> K d$]], <query-mlp>, level2-colour),
  node((0, 4), text(size: 7.5pt, fill: rgb("#a0620a"))[
    one MLP per category\ (4, own weights)\
    #text(style: "italic")[v0, v1: a learned\ vector instead, the\ same for all units]
  ]),
  edge(<self-token>, <query-mlp>, "->"),

  box-node((1, 4), [attention\ $K$ queries, $N$ keys], <ally-units-attention>, level2-colour),
  box-node((2, 4), [attention\ $K$ queries, $N$ keys], <enemy-units-attention>, level2-colour),
  box-node((3, 4), [attention\ $K$ queries, $N$ keys], <ally-buildings-attention>, level2-colour),
  box-node((4, 4), [attention\ $K$ queries, $N$ keys], <enemy-buildings-attention>, level2-colour),
  node(
    enclose: (<ally-units-attention>, <enemy-buildings-attention>), name: <level2>,
    stroke: (paint: rgb("#c07a10"), dash: "dotted"), corner-radius: 5pt, inset: 4pt,
  ),
  node((7, 4), text(fill: rgb("#c07a10"))[*Level 2*\ CategoryAggregation\ (one per category)]),

  edge(<query-mlp>, (0.75, 3), (0.75, 4), "->", stroke: rgb("#c07a10"), snap-to: (auto, <ally-units-attention>)),
  edge((0.75, 3), (1.75, 3), (1.75, 4), "->", stroke: rgb("#c07a10"), snap-to: (auto, <enemy-units-attention>)),
  edge((1.75, 3), (2.75, 3), (2.75, 4), "->", stroke: rgb("#c07a10"), snap-to: (auto, <ally-buildings-attention>)),
  edge((2.75, 3), (3.75, 3), (3.75, 4), "->", stroke: rgb("#c07a10"), snap-to: (auto, <enemy-buildings-attention>)),
  node((2.25, 2.75), text(size: 7pt, fill: rgb("#c07a10"))[queries, $(B, K, d)$ per category]),
  edge(<ally-units-tokens>, <ally-units-attention>, "->", crossing: true, [keys, values], label-side: left, label-size: 7pt, label-pos: 0.3),
  edge(<enemy-units-tokens>, <enemy-units-attention>, "->", crossing: true),
  edge(<ally-buildings-tokens>, <ally-buildings-attention>, "->", crossing: true),
  edge(<enemy-buildings-tokens>, <enemy-buildings-attention>, "->", crossing: true),

  // Context and terrain
  box-node((5, 2), [MLP], <context-mlp>, level1-colour),
  box-node((6, 2), [CNN 16, 32, 32\ + Linear], <terrain-cnn>, level1-colour),
  edge(<context-input>, <context-mlp>, "->"),
  edge(<terrain-input>, <terrain-cnn>, "->"),

  // Level 3: the sequence of tokens and the transformer. The wide boxes span columns (enclose), so that they do not
  // widen one; the arrows into the sequence snap to its border.
  node(
    enclose: ((0, 5), (6, 5)), name: <sequence>, fill: token-colour, stroke: 0.6pt, corner-radius: 3pt,
    span[
      sequence of $3 + 4K$ tokens, each projected to $d$ (Linear; the context and terrain ones already are)\
      #shape[$[ t_"self" | K "alliance units" | K "enemy units" | K "alliance buildings" | K "enemy buildings" | "context" | "terrain" ]$]
    ],
  ),
  edge(<self-token>, (-0.62, 2), (-0.62, 5), <sequence>, "->", [position 0], label-pos: 0.5, label-side: right, label-size: 7pt),
  edge(<ally-units-attention>, (1, 5), "->", snap-to: (auto, <sequence>)),
  edge(<enemy-units-attention>, (2, 5), "->", snap-to: (auto, <sequence>)),
  edge(<ally-buildings-attention>, (3, 5), "->", snap-to: (auto, <sequence>)),
  edge(<enemy-buildings-attention>, (4, 5), "->", snap-to: (auto, <sequence>)),
  edge(<context-mlp>, (5, 5), "->", snap-to: (auto, <sequence>)),
  edge(<terrain-cnn>, (6, 5), "->", snap-to: (auto, <sequence>)),

  node(
    enclose: ((1, 6), (5, 6)), name: <transformer>, fill: level3-colour, stroke: 0.6pt, corner-radius: 3pt,
    span[Transformer encoder: self-attention between all the tokens\ #shape[1 layer, 1 head, feedforward 128]],
  ),
  node((7, 6), text(fill: rgb("#6a4a9a"))[*Level 3*]),
  edge((3, 5), (3, 6), "->", snap-to: (<sequence>, <transformer>)),
  node(
    enclose: ((1, 7), (5, 7)), name: <embedding>, fill: token-colour,
    stroke: (paint: luma(120), dash: "dashed", thickness: 0.5pt), corner-radius: 8pt,
    span[read position 0: the unit's own token, after attention #shape[$(B, d)$]],
  ),
  edge((3, 6), (3, 7), "->", snap-to: (<transformer>, <embedding>)),

  // Action heads
  node(
    enclose: ((2, 8), (4, 8)), name: <action-mlp>, fill: head-colour, stroke: 0.6pt, corner-radius: 3pt,
    span[action MLP #shape[$d -> 64 -> 32 -> n_"commands" + 4$]],
  ),
  edge((3, 7), (3, 8), "->", snap-to: (<embedding>, <action-mlp>)),
  box-node((2, 9), [*command*\ logits masked by\ command_mask\ → Categorical], <command>, head-colour, width: 3cm),
  box-node((4, 9), [*target point*\ $(mu_x, mu_z, log sigma_x, log sigma_z)$\ → Gaussian squashed\ into the map], <target>, head-colour, width: 4cm),
  edge((2, 8), <command>, "->", snap-to: (<action-mlp>, auto)),
  edge((4, 8), <target>, "->", snap-to: (<action-mlp>, auto)),
))

#pagebreak()
// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
= Centralized critic until 2026-11-28 (training only)

Its own weights. It sees the whole game (every alliance visible) and gives one value per alliance; PPO uses the
alliance's ($V_"alliance"$). It is called *once per unit*: its lists are filled from that unit's point of view (the unit
itself in row 0, positions relative to it, sorted by distance to it), so two units of the same alliance can get
different values. $M$ = number of enemy alliances (1 in every scenario so far). Code names in parentheses.

#fit(diagram(
  spacing: (5mm, 9mm),
  edge-stroke: 0.6pt,
  mark-scale: 70%,

  // Columns: 0-1 the alliance, 2-3 enemy alliance 1, 4 the others, 5-6 enemy alliance M, 7 context, 8 terrain.
  box-node((0, 0), [*alliance units*\ #shape[the unit itself in row 0\ (allyteam0_units)]], <units-0>, input-colour, width: 3cm),
  box-node((1, 0), [*alliance buildings*\ #shape[(allyteam0_buildings)]], <buildings-0>, input-colour, width: 3cm),
  box-node((2, 0), [*enemy alliance 1\ units*\ #shape[(allyteam1_units)]], <units-1>, input-colour, width: 3cm),
  box-node((3, 0), [*enemy alliance 1\ buildings*], <buildings-1>, input-colour, width: 3cm),
  node((4, 0), text(size: 14pt)[…]),
  box-node((5, 0), [*enemy alliance $M$\ units*\ #shape[(allyteam#emph[M]\_units)]], <units-m>, input-colour, width: 3cm),
  box-node((6, 0), [*enemy alliance $M$\ buildings*], <buildings-m>, input-colour, width: 3cm),
  box-node((7, 0), [*context*], <context>, input-colour, width: 2.2cm),
  box-node((8, 0), [*terrain*], <terrain>, input-colour, width: 2.2cm),

  box-node((0, 1), [EntityEncoder], <units-0-encoder>, level1-colour),
  box-node((1, 1), [EntityEncoder], <buildings-0-encoder>, level1-colour),
  box-node((2, 1), [EntityEncoder], <units-1-encoder>, level1-colour),
  box-node((3, 1), [EntityEncoder], <buildings-1-encoder>, level1-colour),
  box-node((5, 1), [EntityEncoder], <units-m-encoder>, level1-colour),
  box-node((6, 1), [EntityEncoder], <buildings-m-encoder>, level1-colour),
  node(
    enclose: (<units-0-encoder>, <buildings-m-encoder>),
    stroke: (paint: rgb("#3c8a3c"), dash: "dotted"), corner-radius: 5pt, inset: 4pt,
  ),
  node((9, 1), text(fill: rgb("#3c8a3c"))[*Level 1*\ one encoder, the\ critic's own weights]),
  edge(<units-0>, <units-0-encoder>, "->"),
  edge(<buildings-0>, <buildings-0-encoder>, "->"),
  edge(<units-1>, <units-1-encoder>, "->"),
  edge(<buildings-1>, <buildings-1-encoder>, "->"),
  edge(<units-m>, <units-m-encoder>, "->"),
  edge(<buildings-m>, <buildings-m-encoder>, "->"),

  box-node((0, 2), [attention\ learned query], <units-0-aggregation>, level2-colour),
  box-node((1, 2), [attention\ learned query], <buildings-0-aggregation>, level2-colour),
  box-node((2, 2), [attention\ learned query], <units-1-aggregation>, level2-colour),
  box-node((3, 2), [attention\ learned query], <buildings-1-aggregation>, level2-colour),
  box-node((5, 2), [attention\ learned query], <units-m-aggregation>, level2-colour),
  box-node((6, 2), [attention\ learned query], <buildings-m-aggregation>, level2-colour),
  node((9, 2), text(fill: rgb("#c07a10"))[*Level 2*\ one aggregation (own\ weights) per alliance\ and kind: the enemy\ alliances are not\ interchangeable]),
  edge(<units-0-encoder>, <units-0-aggregation>, "->"),
  edge(<buildings-0-encoder>, <buildings-0-aggregation>, "->"),
  edge(<units-1-encoder>, <units-1-aggregation>, "->"),
  edge(<buildings-1-encoder>, <buildings-1-aggregation>, "->"),
  edge(<units-m-encoder>, <units-m-aggregation>, "->"),
  edge(<buildings-m-encoder>, <buildings-m-aggregation>, "->"),
  box-node((7, 2), [MLP], <critic-context-mlp>, level1-colour),
  box-node((8, 2), [CNN + Linear], <critic-terrain-cnn>, level1-colour),
  edge(<context>, <critic-context-mlp>, "->"),
  edge(<terrain>, <critic-terrain-cnn>, "->"),

  node(
    enclose: ((0, 3), (8, 3)), name: <critic-sequence>, fill: token-colour, stroke: 0.6pt, corner-radius: 3pt,
    span(height: 4.2em)[
      sequence of $3(M + 1) + 2$ tokens\
      #shape[$[ "CLS"_"alliance" | "CLS"_1 | … | "CLS"_M | "units"_"alliance" | "buildings"_"alliance" | "units"_1 | "buildings"_1 | … | "units"_M | "buildings"_M | "context" | "terrain" ]$]\
      #shape[CLS: learned tokens, one per alliance (they play the role of $t_"self"$ in the actor)]
    ],
  ),
  edge(<units-0-aggregation>, (0, 3), "->", snap-to: (auto, <critic-sequence>)),
  edge(<buildings-0-aggregation>, (1, 3), "->", snap-to: (auto, <critic-sequence>)),
  edge(<units-1-aggregation>, (2, 3), "->", snap-to: (auto, <critic-sequence>)),
  edge(<buildings-1-aggregation>, (3, 3), "->", snap-to: (auto, <critic-sequence>)),
  edge(<units-m-aggregation>, (5, 3), "->", snap-to: (auto, <critic-sequence>)),
  edge(<buildings-m-aggregation>, (6, 3), "->", snap-to: (auto, <critic-sequence>)),
  edge(<critic-context-mlp>, (7, 3), "->", snap-to: (auto, <critic-sequence>)),
  edge(<critic-terrain-cnn>, (8, 3), "->", snap-to: (auto, <critic-sequence>)),

  node(
    enclose: ((2, 4), (6, 4)), name: <critic-transformer>, fill: level3-colour, stroke: 0.6pt, corner-radius: 3pt,
    span[Transformer encoder: self-attention between all the tokens\ #shape[1 layer, 1 head, feedforward 128]],
  ),
  node((9, 4), text(fill: rgb("#6a4a9a"))[*Level 3*]),
  edge((4, 3), (4, 4), "->", snap-to: (<critic-sequence>, <critic-transformer>)),
  box-node((2, 5), [Linear on $"CLS"_"alliance"$ → $V_"alliance"$\ #shape[used by PPO]], <value-0>, head-colour),
  box-node((4, 5), [Linear on $"CLS"_1$ → $V_1$\ #shape[computed, never trained]], <value-1>, head-colour),
  node((5, 5), text(size: 14pt)[…]),
  box-node((6, 5), [Linear on $"CLS"_M$ → $V_M$\ #shape[computed, never trained]], <value-m>, head-colour),
  edge((2, 4), <value-0>, "->", snap-to: (<critic-transformer>, auto)),
  edge((4, 4), <value-1>, "->", snap-to: (<critic-transformer>, auto)),
  edge((6, 4), <value-m>, "->", snap-to: (<critic-transformer>, auto)),
))
