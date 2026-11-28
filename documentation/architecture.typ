// The architecture of BeyondAllReasonModule (src/beyond_all_reason_reinforcement_learning/architecture/), as it is
// since 2026-11-08 (rear-spawn self-play version_2 and after), with the sizes of
// configurations/combined_arms_commander_rear_spawn_self_play_ppo.py.
//
// Compile:       typst compile documentation/architecture.typ
// Live preview:  typst watch documentation/architecture.typ   (recompiles on every save; open the PDF beside it)
// To move a box, change its coordinates (x, y): the arrows follow, as they join boxes by name.

#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#set page(paper: "a4", flipped: true, margin: 1.2cm)

// A diagram scaled down to the room left on its page (A4 landscape), never up.
#let fit(body) = block(height: 1fr, width: 100%, layout(size => {
  let natural = measure(body)
  let factor = calc.min(1.0, size.width / natural.width, size.height / natural.height)
  align(center + horizon, scale(factor * 100%, body, reflow: true))
}))
#set text(size: 9pt, font: "New Computer Modern")

// Colours by role.
#let input-colour = rgb("#e8eef7")
#let level1-colour = rgb("#dcefdc")
#let level2-colour = rgb("#fde9c9")
#let level3-colour = rgb("#e6dcf2")
#let head-colour = rgb("#f6d6d6")
#let token-colour = white

// The text of a box spanning several columns (enclose): of no width for the grid, so that it widens no column.
#let span(body, height: 2.8em) = box(width: 0pt, height: height, place(center + horizon, box(width: 30cm, align(center, body))))

#let shape(size) = text(size: 7.5pt, fill: luma(90), size)

#let box-node(position, body, name, fill, ..arguments) = node(
  position, body, name: name, fill: fill, stroke: 0.6pt, corner-radius: 3pt, inset: 6pt, ..arguments,
)
#let token-node(position, body, name, ..arguments) = node(
  position, body, name: name, fill: token-colour, stroke: (paint: luma(120), dash: "dashed", thickness: 0.5pt),
  corner-radius: 8pt, inset: 4pt, ..arguments,
)

// ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
= Actor (one unit's decision)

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
= Centralized critic (training only)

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
