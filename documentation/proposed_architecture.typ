// The architecture since 2026-11-28 (observation version 3, decided and implemented that day, the critic called once
// per alliance by Maxalaar_Reinforcement_Learning's group_critic): the ally alliance and each enemy alliance apart,
// is_vital, the entity counts. architecture.typ: the one before.
//
// Compile:       typst compile documentation/proposed_architecture.typ
// Live preview:  typst watch documentation/proposed_architecture.typ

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
    span[action MLP, command and target point: unchanged],
  ),
  edge((3, 7), (3, 8), "->", snap-to: (<embedding>, <action-mlp>)),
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
  [*What*], [*Now (versions 1, 2)*], [*Version 3*],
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
