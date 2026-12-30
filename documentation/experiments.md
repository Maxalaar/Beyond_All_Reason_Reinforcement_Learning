# Experiments and their results

Names shortened on 2026-12-21 (configurations and their folders in experiments/, on every machine):
combined_arms_commander_rear_spawn_self_play_ppo_large_machine → rear_spawn_self_play,
combined_arms_commander_rear_spawn_self_play_ppo → rear_spawn_self_play_ppo,
combined_arms_commander_rear_spawn_self_play_appo(_trial_2026-12-03) → rear_spawn_self_play_appo(_trial_2026-12-03),
combined_arms_commander_large_arena_self_play_ppo_large_machine → large_arena_self_play (its folder on marrvin renamed
only when the league's training, which restarts from it, stops); the league's training keeps its long name until it
stops. The logs and files inside the folders keep the old names.

Every training, oldest first, with what it taught. The folders are in `experiments/<machine>/<configuration>/`, those of the configurations not used anymore in
`legacy/experiments/` with their configurations in `legacy/configurations/` (not versioned; see
[project_map.md](project_map.md)); the evaluations are `scripts/play_games.py` runs, their logs in the `evaluations/`
of the training evaluated (`base/version_N/evaluations/`; `reinforcement_learning/base/version_N/evaluations/` for the
trainings started before 2026-12-21, all those below: the versions of the new layout are numbered from 0 again).
In self-play, the victory rate a training logs (~50 %) says nothing of its level: only games against a script or
another checkpoint do.

## Summary of the rear-spawn self-play (the current line)

`rear_spawn_self_play_ppo`: a commander and combined arms per side, spawned at the rear of
their half; the game ends when a commander dies.

| Version | Dates | Observation, architecture | Iterations | Against AttackNearest | Head to head |
|---|---|---|---|---|---|
| version_0 | until 2026-11-05 | version 1, learned queries, a dead unit's reward 0 | 1270 | 75.8 % (817 games) | — |
| version_1 | 2026-11-06 | version 1, learned queries, team outcome (+1/-1 for the whole team) | 3585 | 82 of 109 games at iteration 984; 18 of 20 from ONNX | iteration 3585 against version_0 (1270): 42 % victories, 38 % defeats, 20 % draws (100 games) |
| version_2 | 2026-11-08 | version 2, queries from the unit's token | 614 | — | the critic died at iteration 614 (explained variance 0.75 → 0, no NaN) |
| version_3 | 2026-11-08 to 2026-11-10 | the same as version_2, rerun | 5034 | 74.5 % | lost to version_1 (40.5 %) and version_0 (35 %); entropy -5.7 |
| version_4 | 2026-11-28 to 2026-11-29 | version 3 (alliances apart, is_vital, counts), critic per alliance | 1506 | 76.5 % (200 games, both sides) | against version_1 (iteration 984): 24.5 % victories, 26.5 % defeats, 49 % draws (200 games) |

## version_4 (2026-11-28 22:50 to 2026-11-29 10:20)

Observation version 3 and the alliance architecture (pages 1 to 5 of [architecture.pdf](architecture.pdf)),
`group_critic`, `terminate_dead_agents`, `critic_observation_once_per_alliance`, `batch_mode` `"truncate_episodes"`.
Stopped by the user at iteration 1506 (checkpoint_000300, deleted on 2026-12-04 with every checkpoint but the 10
latest of each version, as version_1's iteration 984).

- The critic stayed healthy throughout: explained variance 0.95 to 0.98 (minimum 0.89), no NaN.
- Entropy: 1.57 → -1.47 (iteration 315) → -5.1 (715) → -7.4 (1010), then stable between -6.1 and -7.6.
- Draws rose after iteration 900: 1.5 % until 1000, 5.5 % at 1200, 7 % at 1350, 12 % at 1500; episodes from 39 to
  ~61 decisions. The same start as combined_arms_self_play_ppo version_2 (draws 25-38 %).
- 5 restarts: 2 memory stops (91-92 %, 00:25 and 00:49), 2 workers killed by Ray's memory monitor (95 %) while a game
  window was open beside it (09:51, 09:53), 1 memory stop (10:16, a window again). Each resumed from its checkpoint.
- Memory, between engine restarts: engines +0.22 GB/h (reset by `games_before_engine_restart`), the rest (learner,
  env runners, object store) +0.25 GB/h, reset only by a resume: a memory stop every ~10 hours.
- Against version_1 (iteration 984), 3 games in the window: 1 victory, 2 draws, 92 decisions per game.
- Against version_1 (iteration 984), 200 games without window, 100 on each side (2026-11-29,
  `version_4/evaluations/against_version_1_iteration_984_2026-11-29.log`): **24.5 % victories, 26.5 % defeats, 49 %
  draws**, 84 decisions per game (27/24/49 % on team 0, 22/29/49 % on team 1). As strong as version_1, no more: half
  the games end at the time limit, where version_1 against version_0 drew 20 %. The draws seen in its self-play (12 %)
  are worse against another policy.
- Against AttackNearest, 200 games, 100 on each side (2026-11-29,
  `version_4/evaluations/against_attack_nearest_2026-11-29.log`): **76.5 % victories, 23.5 % defeats, no
  draw**, 33 decisions per game (80 % on team 0, 73 % on team 1). The level of versions 0, 1 and 3 (74.5 to 75.8 %):
  the draws come only against a policy, which does not rush in as the script does.

## Terrain once per alliance (2026-11-29)

The terrain (64 × 64 × 4 float32, 64 kB of a unit's ~78 kB) is the same for every unit of an alliance: stored once
per alliance and decision step since `terrain_once_per_alliance` (see CLAUDE.md). A batch of 12288 agent steps holds
~72 MB of terrain instead of ~786 MB. A throwaway training of 12 iterations with it, against version_4 resumed
(both a few minutes in):

| Process | Without | With |
|---|---|---|
| Driver | 1.2 GB | 0.8 GB |
| Algorithm | 2.9 GB | 1.4 GB |
| Learner | 4.7 GB | 3.1 GB |
| 2 env runners | 4.9 GB | 2.3 GB |
| 2 engines | 7.1 GB | 7.0 GB |

About 6 GB less, at the same time per iteration (~27 s). Its exported policy played 2 games from ONNX in the engine.

## A larger machine: PPO and APPO (2026-12-02 to 2026-12-03)

The same game on a machine of 40 threads (2 Xeon Silver 4114), 188 GB of RAM and a 24 GB GPU (Quadro P6000); short
runs of a few minutes to size it, then the trainings below.

- `rear_spawn_self_play`: PPO with 12 env runners, batches of 49152 agent
  steps, minibatches of 2048 (the same 240 gradient steps per iteration): ~415 agent steps per second, an iteration of
  ~107 s of which ~66 s of update, while the engines wait. 3 CPUs for the learner changed nothing: its work on CPU (the
  advantages per alliance) is sequential Python. The environment's HangTimeout went from 60 to 600 s, as the engines
  of cut games wait through the update. Measured before `terrain_once_per_alliance` was added to it (2026-12-03).
- `rear_spawn_self_play_appo`: APPO, sampling while learning, with the critic per alliance
  (V-trace once per alliance, the importance ratio of an alliance the product of its units'). Agent steps sampled per
  second, ~7 minutes each:

| Setting | Agent steps per second | Threads used | RAM |
|---|---|---|---|
| 12 runners | 1000 | 30 of 40 | |
| 16 runners | 1125 | 34 | |
| 20 runners | 1020 | 36 (the runners' Python starves) | |
| 12 runners, 2 games each | 1058 | 29 | 121 GB |
| 12 runners, 2 games each, inference on GPU | 1137 | 27 | 129 GB |
| 16 runners, inference on GPU (kept) | 1202 | 33 | 98 GB |

  About 3 times PPO's rate. The sampling is the limit: each runner's Python takes a core beside its engine's ~1.1.
  To watch: `group_rho_truncated_fraction` (an alliance's ratio is a product of up to 19) and the explained variance.
- APPO version_0 (2026-12-03, 4 h, 1421 iterations, 18.8 M agent steps, ~1300 per second): technically healthy (16
  runners throughout, explained variance 0.99, |log rho| ~0.15) but degenerate. From ~1.3 h, team 0 won ~95 % of its
  games (49 % before): both commanders went to the same corner of the map, (0.07, 0.98), the rear of team 0's half,
  whatever their side or start; the other units' targets stayed varied. No PPO training ever did this. Its critic read
  the units' observations and its advantages were not standardized: the critic per alliance was then made one
  pipeline for PPO and APPO (the same critic table, keys once per alliance, standardization), before training APPO
  again.
- APPO version_1 (from 2026-12-03 23:43): the common pipeline, critic and terrain once per alliance, standardized
  advantages, each batch learned from twice. ~10 s and ~13 k agent steps per iteration (~1300 per second, as
  version_0). A profile of one env runner (py-spy, 60 s): 50 % waiting for the engine, 36 % `encode_observation`, 4 %
  the network, ~10 % the rest of RLlib. Its learner waited for batches ~70 % of the time: the configuration now learns
  from each batch 4 times, for the next training. At 00:36 its 16 engines segfaulted (an engine check from a worktree
  linked to game_data reinstalled libSkirmishAI.so under them), resumed from checkpoint_000004 (iteration 300); stopped
  by the user at iteration 328 (2026-12-04 00:43, 4.1 M agent steps, explained variance still about 0, victory rate
  ~50 %, no team ahead), to train again with the faster observation encoding.
- The observation encoding by tables (Beyond_All_Reason_Environment, 2026-12-04, `encode_observations`): each
  decision's units in arrays, chassis and weapons once per unit type, the critic's lists once per alliance; the same
  observations value for value (versions 1, 2, 3, against the former encoding kept in the tests). On 38 units with this
  configuration, 268 ms → 29 ms per decision (the machine busy with the training); 17 ms on average in real games.
- APPO version_2 (2026-12-04 01:00 to 12:13): version_1's configuration with the table encoding and each batch learned
  from 4 times. Stopped by the user at iteration ~3940 (11.2 h, 66 M agent steps, checkpoint_000064), technically
  healthy throughout (16 runners, no error, no restart, |log rho| ~0.2, truncated ratios ~0.44, RAM ~100 GB). Agent
  steps per second: ~1430 in the first hour, ~1560 at 4.6 h, ~2270 at 11 h (shorter games: ~31 → ~25 decisions).
  Explained variance 0.25-0.69 in the first hour, ~0.64 at 4.6 h, 0.9-0.99 from 10 h. But self-play lost its
  balance, side against side: team 0's victory rate fell from ~50 % (until 2.2 h) to ~1.5 % (3.3 to 4.2 h), swung to
  ~62 % (4.4 to 5.3 h), then fell again to ~1 % from 8 h until the stop (team 1 winning ~99 %, returns ~-0.85
  against ~+0.7), the entropy falling meanwhile (1.58 → 1.31 at 4.6 h → 0.74). Not yet looked at: what team 1 does
  (the commanders' targets), from its 10 latest checkpoints (000055 to 000064, team 1 winning ~99 %). Its output in
  version_2/training.log.
- PPO large machine version_0 (2026-12-04 14:46 to 2026-12-07 6:40, diverged): the engines with WorkerThreadCount 2 (one worker
  thread; the default took 19 per engine and oversubscribed the machine, agent steps per second with random actions:
  12 engines 1811 by default, 4275 with 2; 20 engines 5340 with 2) and 18 runners. ~64 s per iteration (~13 s of
  sampling, ~46 s of update), ~775 agent steps per second (12 runners by default ~545, Ultralisk version_4 ~475). No
  error, no restart, RAM ~50 %. At 22 h (iteration 1205, 59.5 M agent steps): self-play balanced (~45-50 %), explained
  variance 0.61 (1 M) → 0.80 (20 M) → 0.88, below version_4's 0.95-0.97 from its first million (a gap from the first
  iterations, not explained yet: the batches 4 times larger, or the code since version_4, terrain and critic tables);
  entropy 1.4 → -9.4 (40 M) → -7.8, twice slower than version_4 (-6.5 at 20 M); KL per iteration ~0.013-0.016 from
  the start, episodes ~52 decisions since iteration 300. Evaluated at checkpoint_000117 (2026-12-05, 100 games each,
  half on each side, `version_0/evaluations/`): **against AttackNearest 67 % victories, 33 % defeats** (version_4 at
  iteration 1506: 76.5 %); **against Ultralisk version_4's checkpoint_000469 (its last) 54 % victories, 45 % defeats,
  1 % draws**, about its level. checkpoint_000152 (iteration ~1520, 75 M agent steps, 2026-12-05 19 h) against
  checkpoint_000117 (~1170, 58 M): **48 % victories, 48 % defeats, 4 % draws** (100 games): no progress in those ~6 h,
  the explained variance (~0.85) and the entropy (~-8) flat meanwhile. checkpoint_000236 (iteration ~2360, 117 M,
  2026-12-06 7 h) against checkpoint_000117: **60 % victories, 36 % defeats, 4 % draws** (60 % on each side; ~2.4
  standard deviations from even): progress after all, the curves flat (explained variance ~0.86, entropy -8 → -7).
  But checkpoint_000236 against version_4's checkpoint_000469: **49 % victories, 50 % defeats, 1 % draws**, as
  checkpoint_000117 (54 / 45); against AttackNearest **74 % victories, 25 % defeats** (checkpoint_000117: 67 %, within
  the noise of 100 games). Not transitive: better than its own past, not better than version_4. Version_4's checkpoints received from Hugging Face hold only `policies/`: play_games.py
  takes them since (team_controller, 2026-12-05). Videos of checkpoint_000117 against itself in
  `videos/` (2026-12-05).
  Then the self-play tilted (2026-12-06 from ~11 h): team 0's victories 45 % → 32 % at 19 h (defeats 64 %), the
  entropy falling faster (-7.4 → -10.7, then -19 and -22), `nan/inf` gradients from 17:45 (RLlib sets them to zero),
  and at iteration 2858 (19:13, ~142 M agent steps) the entropy and the KL became NaN; the sampled agent steps too, so
  the trial failed (`ValueError: cannot convert float NaN to integer` in synchronous_parallel_sample). Each restore
  from checkpoint_000287 diverged again within a few iterations: 101 failures (maximum_trial_failures 100), trial
  ERROR at 2026-12-07 6:40, training.log 11 GB (the warnings print whole tensors). No floor on the target's standard
  deviation (_BoundedTarget) let the entropy collapse; the best measured level stays checkpoint_000236. Since
  2026-12-09 the target is a Beta per coordinate (_BetaTarget, its parameters capped), the squashed Gaussian removed.
  Seen in its exported policies (2026-12-09): checkpoint_000287 and checkpoint_000288 give target means of 19 to 42
  before tanh (the edge from ~3) and NaN; the 8 before them play.
- PPO large machine version_1 (from 2026-12-09 19:34, marrvin): the same configuration, the target a Beta,
  maximum_trial_failures 5. In its first 870 iterations: no NaN, no restart; entropy 1.5 → -0.9, falling slowly
  (version_0: -7.5 at iteration 650; the two distributions' entropies are not comparable in level); explained variance
  0.8 from iteration ~200 (version_0: ~400); but team 0's self-play victories stay at 32-38 % from iteration ~100,
  where version_0 and the Ultralisk versions stayed near 50 % (the Beta is mirror-symmetric, the map too; not
  explained). checkpoint_000095 (iteration ~950, 2026-12-10) against AttackNearest, 100 games, half on each side
  (`version_1/evaluations/checkpoint_000095_against_attack_nearest_2026-12-10.log`): **84 % victories, 16 % defeats**,
  the best measured (version_4: 76.5 %, version_0's checkpoint_000236: 74 %); 78 % as team 0, 90 % as team 1, the same
  side as the self-play's.
  Stopped by the user on 2026-12-15 at iteration ~6820 (checkpoint_000682): no NaN and no restart in 5.6 days, entropy
  -2.8 (flat from iteration ~4500), explained variance ~0.8, self-play victories of team 0 at 28-36 % to the end, RAM
  +1 point per 4 h (62 % at most). From 2026-12-11 03:45 every export failed: the library's _export_in_process took a
  new argument (formats) while the training ran, its spawned export process loading the new code; the 10 kept
  checkpoints (673-682) exported afterwards with scripts/export_policies.py. checkpoint_000682 against AttackNearest,
  100 games, half on each side, 16 environment runners
  (`version_1/evaluations/checkpoint_000682_against_attack_nearest_2026-12-15.log`): **86 % victories, 14 % defeats**,
  90 % as team 0, 82 % as team 1 (the side difference reversed from checkpoint_000095's: within the noise of 50 games),
  games of 36 decisions (32 for checkpoint_000095).
  The same checkpoint on combined_arms_commander_large_arena (57 units per side, 2048×2048, 4 game-minutes), 100
  games, half on each side, its lists kept at 18 allies and 19 enemies (the observation it was trained on)
  (`version_1/evaluations/checkpoint_000682_against_attack_nearest_large_arena_2026-12-15.log`): **86 % victories,
  10 % defeats, 4 % draws**, 82 % as team 0, 90 % as team 1, games of 56 decisions. The reference of
  large_arena_self_play, which starts from these weights.
- PPO large arena, large machine (large_arena_self_play, marrvin): the
  configuration above on combined_arms_commander_large_arena, from version_1's checkpoint_000682, the lists sized by
  the game (56 allies, 57 enemies). version_0 (2026-12-15 18:02): every trial failed at its second iteration,
  `ValueError: cannot convert float NaN to integer` in synchronous_parallel_sample, 4 times, stopped by hand (its folder
deleted on marrvin, 2026-12-15). Not the
  policy (no NaN in its losses nor gradients): RLlib's per-agent step count of an agent with no step in a sample is NaN
  (the sum of no value), and a game here spans several samples of an env runner (~225 decisions per game, ~24 per env
  runner and iteration), so the units dead in the previous one have none. Fixed in Maxalaar_Reinforcement_Learning
  (patches/agent_steps_without_sample.py, such counts dropped). version_1 (from 2026-12-15 18:13), with the patch: the
  weights loaded (entropy -2.44 and explained variance 0.98 at iteration 1); iterations 2-4 of ~80 s (sampling ~19 s,
  learning ~60 s) against ~73 s in the arena (23 s, 49 s): the same agent steps per second in sampling, the learning
  longer (lists 3 times longer); the first iteration (~130 s) includes the engines' start. Episodes of ~100 decisions,
  RAM 57 %, GPU 6.8 GB.
  checkpoint_000024 (iteration ~240, 2026-12-15) against its start, the arena's version_1 checkpoint_000682 (its
  lists at 18 and 19), on the large arena, 100 games, half on each side, 8 environment runners beside the training
  (`version_1/evaluations/checkpoint_000024_against_arena_version_1_checkpoint_000682_2026-12-15.log`): **52 %
  victories, 48 % defeats, no draw**, 42 % as team 0, 62 % as team 1, games of 102 decisions: no difference yet
  (± 10 points at 95 % over 100 games).
  checkpoint_000074 (iteration ~740, 2026-12-16) against the same, the same way, 200 games
  (`version_1/evaluations/checkpoint_000074_against_arena_version_1_checkpoint_000682_2026-12-16.log`): **58.5 %
  victories, 40 % defeats, 1.5 % draws**, 48 % as team 0, 69 % as team 1, games of 103 decisions: better than its
  start (± 7 points at 95 % over 200 games).
  checkpoint_000320 (iteration ~3200, 2026-12-18) against the same, the same way, 200 games
  (`version_1/evaluations/checkpoint_000320_against_arena_version_1_checkpoint_000682_2026-12-18.log`): **56 %
  victories, 39 % defeats, 5 % draws**, 48 % as team 0 (10 % draws, games of 156 decisions), 64 % as team 1 (84
  decisions): no gain since checkpoint_000074 (± 7 points), still better than its start.
- PPO large arena with a league (combined_arms_commander_large_arena_league_ppo_large_machine, marrvin): the
  configuration above, from its version_1's checkpoint_000322, half of the games against the policy's earlier
  checkpoints (the library's league/). version_0 (2026-12-20 16:25, 11 iterations, stopped by hand): a trial of the
  league, not a training. No failure nor restart; batches of ~49700 agent steps, all the policy's; iterations 2-11 of
  ~88 s (sampling ~28 s, learning ~60 s) against ~80 s without the league (19 s, 60 s); RAM 55 %; 10 to 17 games per
  iteration. The league held one checkpoint (iteration 1): 34 of the last 50 games won against it.
  version_1 (from 2026-12-20 17:12, marrvin), the same: in its first 690 iterations (16 h), no failure nor restart,
  ~85 s per iteration, RAM 55 → 58 %, entropy flat at -1.7 to -1.9, explained variance ~0.95; 7 checkpoints in the
  league (iterations 1, 100, ..., 600), 48 to 63 % of the last 50 games won against each.
  checkpoint_000070 (iteration ~700, 2026-12-21) against its start, large_arena_self_play's version_1
  checkpoint_000322, 200 games, half on each side, 8 environment runners beside the training
  (`version_1/evaluations/checkpoint_000070_against_large_arena_self_play_version_1_checkpoint_000322_2026-12-21.log`):
  **51.5 % victories, 45 % defeats, 3.5 % draws**, 46 % as team 0, 57 % as team 1, games of 108 decisions: no
  difference from its start (± 7 points at 95 % over 200 games).
  At iteration 1708 (40 h, 2026-12-22): still no failure nor restart, ~82 s per iteration, RAM 61 %, entropy rising
  slowly from -1.85 to -1.5, explained variance 0.97; 18 checkpoints in the league, 58 % on average against the 16
  oldest (their last 50 games each, a draw counting half), no better against the oldest than the recent ones.
  checkpoint_000170 (iteration ~1700, 2026-12-22), the same match
  (`version_1/evaluations/checkpoint_000170_against_large_arena_self_play_version_1_checkpoint_000322_2026-12-22.log`):
  **44.5 % victories, 43 % defeats, 12.5 % draws**, 26 % as team 0 (51 % defeats, 23 % draws, games of 128 decisions),
  63 % as team 1 (35 % defeats, 2 % draws, 91 decisions): still no difference from its start, more draws, and a wider
  gap between the sides. A match beside this training: 8 environment runners at most (RAM 78 %; 12 took it to 87 %, Ray
  kills a worker at 91 %).
  Stopped by the user on 2026-12-22 at iteration ~1720 (checkpoint_000171, 41 h). Diagnosis the same day:
  - Against AttackNearest, 200 games each, half on each side
    (`evaluations/checkpoint_..._against_attack_nearest_2026-12-22.log` of each training): checkpoint_000171 **93.5 %
    victories** (94 % as team 0, 93 % as team 1), its start checkpoint_000322 **86 %** (78 %, 94 %): better by 2.5
    standard deviations, where their match against each other shows nothing.
  - The game favours no side: AttackNearest against itself on the large arena, 400 games, 207 to 193.
  - The policy does: it sees absolute positions, team 0 always on the west, so it learns two mirrored games.
    checkpoint_000171 against itself, 210 same spawns per line, a side's behaviour given to the other by mirroring x in
    its observation and its action (west victories / east victories / draws): as it is 24 / 64 / 11 %; the west's
    behaviour on both sides 49 / 49 / 2 %; the east's on both 26 / 30 / 44 %; exchanged 65 / 20 / 15 %. The advantage
    follows the behaviour: the east's is the stronger.
  - Each update sees ~14 games (~1500 decisions, games of ~110), rewarded by the outcome only, and the 57 units of a
    side share one advantage per time step.

## Factories: before the training (2026-12-22)

`configurations/factories.py` (scenario combined_arms_commander_factories). Its start, the league's
`checkpoint_000171`, whose weights all load, plays it against AttackNearest(move_commander=False): 400 games, sides
swapped, 49 % victories, 40 % defeats, 11 % draws (53.5 % and 45 % over the two series of 200); 93.5 % in the large
arena. It does not see the factories: it was trained without any
building, so its exported observation has no row for them. The new training sees the 2 of each side (its building lists). A game lasts 4.2 minutes (median) and gives
~4800 agent steps for its side.

Trial on marrvin (2026-12-22, 7 updates in 26 minutes, in a folder apart, then stopped; not the training): no error, no
restart.
- 38 to 66 games per update, 52 on average (~14 in the large arena), 196 900 agent steps; an update takes 206 to 249 s,
  about half of it playing, half learning.
- GPU 16 of 24 GB; RAM at most 133 of 188 GB, almost flat after the first update; Ray's object store 14 of its 16 GB
  (what a larger batch would fill first).
- The league (checkpoints every 2 updates there) and the exported policies work. The trial's checkpoint_000001 (6
  updates) against AttackNearest(move_commander=False), 200 games, sides swapped: 51.5 % victories, 37 % defeats,
  11.5 % draws, the level of the start within the noise.
- Fixed: VictoryCallback made a curve victory_rate_against_<n> for each number of enemies left where RLlib had cut the
  episode; the opponents are counted at the start of the game (3 here: the commander and 2 factories).

### factories, version_0 (marrvin, since 2026-12-22 16:22)

From the league's checkpoint_000171. ~3.6 minutes per update, 42 to 56 games each (longer and longer games).
- checkpoint_000010 (update 110, 6.5 hours), 200 games each, sides swapped (`version_0/evaluations/`): against its start
  52 % victories, 46 % defeats, 2 % draws; against AttackNearest(move_commander=False) 44.5 %, 43.5 %, 12 % (its start:
  49 %, 40 %, 11 %). No progress measurable yet, both within the noise (+-7 points). The entropy rises: -1.77 to -1.0.
- checkpoint_000026 (update ~270, 16 hours, 2026-12-23), the same two series: against its start 52.5 % victories, 45 %
  defeats, 2.5 % draws (no difference); against AttackNearest(move_commander=False) **57.5 %**, 33.5 %, 9 %: 8.5 points
  above its start's 49 % (400 games), 2 standard deviations, to be confirmed.
- The same observations (2 games) given to the start and to update ~270: the most likely command's probability 77 % ->
  60 % (median), the target's standard deviation 11 % -> 17 % of the map, another most likely command in 39 % of the
  cases. Sampling its actions costs it nothing: against itself playing the most likely ones, 97 victories, 104 defeats,
  5 draws.
- Stopped on 2026-12-23 at checkpoint_000031 (update 320): `maximum_units` = 100 counted the units over the whole game,
  so the factories stopped after ~3.8 minutes, in more than half of the games against AttackNearest (111 of 200).

### factories, version_1 (marrvin, since 2026-12-23)

From version_0's checkpoint_000031 (its module only), one change: `maximum_units` = 100 is a population limit, the units
alive at once per side, as in the game; the agents take the next numbers without end.
- Before the start, 21 whole games of version_0's update 300 against itself: the factories produce until the end of each
  one, up to 193 units born per side (7.6 minutes), 62 at most alive at once (the limit is never reached).
- The victory rates against AttackNearest above were measured with the former limit: not to be compared with version_1's
  before the start is measured again.
- The start (version_0's checkpoint_000031) with the new limit against AttackNearest(move_commander=False), 400 games,
  sides swapped (`version_1/evaluations/`): **40.7 % victories, 26 % defeats, 33.3 % draws** (the time limit, 8 minutes):
  the reference of version_1. In the training, ~27 % of draws from its first updates, against ~3 % at the end of version_0,
  and ~25 games per update against 37: the losses are replaced, few games are concluded. The user's choice
  (2026-12-23): let it run, the agents may learn to conclude, and a draw is never to count as a defeat. The time limit
  truncates the game: the learning continues it with the critic's value, a draw is not worth 0.
- What version_0's training with the factories brought: the same start against the policy from before the factories (the
  large arena's checkpoint_000171), new limit, 400 games, sides swapped: **53 % victories, 34.7 % defeats, 12.2 % draws**
  (60 % of the games won by someone, 4 standard deviations from equality): a clear but modest progress in 19 hours.
- checkpoint_000014 (update 150, 9.8 hours), the same two baselines (the user's choice), 400 games each: against
  AttackNearest(move_commander=False) **39.8 % victories, 19 % defeats, 41.2 % draws** (start: 40.7, 26, 33.3); against the
  policy from before the factories **55 %, 13.5 %, 31.5 %** (start: 53, 34.7, 12.2). It loses much less, but does not win
  measurably more: the defeats became draws. In the training: 27 % -> 53 % of draws, 22 -> 17 games per update, entropy
  -0.35 -> 0. If the victories stagnate: longer games (the user's idea), first tested without training.
- checkpoint_000033 (update 340, 21 hours), 100 games each: AttackNearest **42 %, 14 %, 44 %**, before the factories
  **50 %, 16 %, 34 %**: nothing measurable since update 150 (+-10 points). In the training: 63 % of draws, entropy 0.33,
  explained variance 0.97 -> 0.88.
- The same checkpoint against itself with 20 minutes, 100 games: 28 % concluded before 8 minutes, 40 % before 12, 51 %
  before 15, 67 % before 20. The side with the most units at 8 minutes wins 37 of the 39 games concluded later, but 14 of
  the 33 draws end with 5 times the enemy's units or more: its units stay ~700 to 1000 elmos from the enemy commander,
  neither blocked nor aiming at it (2 long games looked at). Likely cause: cut at its time limit, a game went on with the
  critic's value, so dominating without concluding was worth almost a victory.

### factories, version_2 (marrvin, since 2026-12-24)

From version_1's checkpoint_000036, update 370 (decided with the user). The changes:
- the time limit ends the game (`time_limit_ends_game`): a draw is worth 0;
- the length of the game in the observation of the units and of the critic, beside the fraction of it gone (observation
  version 4), and drawn for each game between 6 and 12 minutes; the start's networks get weights of 0 for it: the same
  outputs at first;
- the critic alone learns during the first 15 updates (the user's idea, `number_critic_only_iterations`).
Stopped with the user's agreement at update 93 (5 h 50), without error or restart, not evaluated: no progress. Draws at
~80 % from the frozen policy to the end, 0.50 against its own start (0.5: equal), entropy 0.31 -> 0.50, explained variance
0.93 -> 0.72-0.82. Likely cause: ~14 games per update, of which only ~3 with a winner.

### factories, version_3 (marrvin, since 2026-12-24)

From version_2's checkpoint_000000, update 10: the policy still version_1's last one, the critic already learning that a
draw is worth 0. The changes (decided with the user):
- against AttackNearest(move_commander=False) only, no self-play nor league: more games with a winner, and an opponent
  that does not change, so that a rising victory rate is a policy that improves;
- games of 20 to 30 minutes instead of 6 to 12, a draw still worth 0;
- gamma 0.998 instead of 0.995;
- the critic alone during the first 15 updates again.
Stopped by the user's choice after ~15 updates, during the critic's phase (the policy never learnt): the start already
won 84 % of the games, 15 % of defeats, ~1 % of draws (~225 games, version_1's last policy with its exploration), against
42 %, 14 % and 44 % in 8 minutes: most of the draws of the 8 minutes were victories short of time.

### factories, version_4 (marrvin, 2026-12-24 21:53 to 2026-12-25 10:10)

version_3's settings (20 to 30 minutes, a draw worth 0, gamma 0.998, the critic alone during 15 updates, from version_2's
checkpoint_000000), but self-play and the league again, as in version_2 (decided with the user): AttackNearest leaves
little to learn. To do at the evaluation: the same checkpoint with the true clock, then with a fixed one (a real game has
no time limit).
A first version_4 (17:54, its folder deleted with the user's agreement, 44 updates) filled the machine's memory: 82 % at
update 10, 88 % at update 43, then Ray killed runners from 21:13 and the learner ran out of GPU memory at 21:22. Cause:
RLlib's runners kept every chunk of a running game, with its observations, until the end of the game; without a killed
runner's steps, RLlib makes all the others sample a second time, a batch nearly twice as large (read in RLlib's code: the
likely cause of the GPU's failure). Corrected by the library's patches/ongoing_episode_chunks.py; launched again from the
start at 21:53, 18 runners: 64 % at update 7 against 80 %, flat since update 2. In the first one, ~20 % of draws and ~5
games with a winner per update, against 80 % and ~3 in version_2.
Evaluations: the two baselines, on the scenario's 8 minutes as before (`play_games.py --scenario
combined_arms_commander_factories`).

**Stopped at update 167 (12 h 15, 941 games), nothing learnt**: score against its start 0.46 at update 50, 0.63 at best at
update 75, 0.33 at update 140, 0.39 at the end (50 games each, 0.5 is even); entropy 0.31 → 0.45; critic 0.91-0.98;
draws 20-25 %. The memory held (67 %). Not evaluated against the two baselines. The likely reason (the user's): an update holds
5 to 6 finished games only, ~5000 different moments, whose advantage ~20 units share.

**Invalid gradients, found after the stop** (2026-12-25): from update 41 on, ~39 % of the minibatches had NaN gradients in
the critic (its reading of the enemy alliance, sometimes also the ally one; in the two checkpoints looked at, never the
policy), set to zero by RLlib with a warning nobody read. PyTorch's memory-efficient attention on the Quadro P6000:
reproduced with version_4's weights on made-up observations (up to 11 batches of 12), none with the exact attention, now
imposed by BeyondAllReasonModule. Versions 0 to 3 had none. Now an error per update names the parameters
(maxalaar_reinforcement_learning/training/invalid_gradients.py), and the curve learning/invalid_gradients counts them.

### factories, version_5 (marrvin, since 2026-12-25)

More games per update: a decision every 3.2 s (`decision_interval_frames=96`) and a fifth of the units learning
(`learning_agent_share=0.2`, drawn at their birth, the commander always; every unit plays with the same policy). The rest
of version_4, same start. The critic alone for 4 updates, a checkpoint every 2, one in the league every 20.
Measured on a throwaway run of 7 updates (1 h 45): ~110 finished games per update (5 to 6 in version_4), ~440 per hour
(77), ~15 min per update, ~10 % of draws, memory 63 %, GPU 17.5 of 24 GB.

Against its start (the policy of version_2's checkpoint_000000), 400 games of 20 to 30 minutes, sides swapped, a draw
counting for half:

| Checkpoint | Update | Victories | Defeats | Draws | Score |
|---|---|---|---|---|---|
| 19 | 40 | 44.8 % | 42.2 % | 13.0 % | 0.51 ± 0.05 |
| 39 | 80 | 48.8 % | 35.5 % | 15.8 % | 0.57 ± 0.04 |

In the league, over the last 50 games against the start: 0.51 at update 41, 0.66 at update 80, 0.72 at update 131.
From update 44 on, 15 environment runners instead of 18: Ray killed 3 for the memory (91 %) during the first evaluation
(8 engines beside the training), and their restart failed, see the library's patches/env_runner_restart.py.

Stopped by the user at update 170 (checkpoint_000084, 2026-12-27): no measurable gain since update 80 (in the league at
update 170: 0.65 to 0.69 against updates 1 to 60, ~0.50 against 80 to 120, 0.43 and 0.46 against 140 and 160). Seen by
the user on videos (videos/factories/version_5_update_170/): the commander seeks the fight with the enemy's, and a won
game is not finished, units asleep in a corner.

### factories, version_6 (marrvin, 2026-12-27 to 2026-12-29)

version_5 with a policy for the commander and one for every other unit, copies of version_5's at update 170, and one
critic for the team, version_5's; gamma 0.996 instead of 0.998, to win sooner; the critic alone for 4 updates.
Two differences come with the two policies: the gradient of each network is clipped apart (policy and critic together
before), and the minibatches are shuffled from the first epoch (from the second before).
Checked first on a throwaway run of 6 updates in the real game (batches 4 times smaller): resumed after a failure with its
three networks, a killed environment runner restarted, no invalid gradient, explained variance of the critic 0.96 to 0.98.

Stopped by the user at update 183 (2026-12-29, checkpoint_000090 at update 182), after 45 h without a failure. Against its
start (version_5 at update 170), 400 games of 20 to 30 minutes, sides swapped, no exploration; the reward is victories
minus defeats:

| Update | Victories | Defeats | Draws | Reward | Score |
|---|---|---|---|---|---|
| 60 | 49.8 % | 38.5 % | 11.8 % | +0.11 ± 0.09 | 0.56 |
| 120 | 56.5 % | 29.2 % | 14.2 % | +0.27 ± 0.09 | 0.64 |
| 180 | 63.0 % | 29.8 % | 7.2 % | +0.33 ± 0.09 | 0.67 |

Better from 60 to 180 (+0.22 ± 0.13); from 120 to 180 the gain is within the margin. In training, the games became shorter
(14.7 to 13.3 minutes) and the draws fewer (14 % to 8 %). The league's 50 latest games against the start did not show it: 0.65 at
update 28 already, 0.65 at update 183.

Update 182 (checkpoint_000090) against the two baselines, on the scenario's 8 minutes, 100 games each (about ± 10 points):
AttackNearest(move_commander=False) **57 % victories, 17 % defeats, 26 % draws** (version_1's update 340: 42, 14, 44); the policy
from before the factories **64 %, 10 %, 26 %** (50, 16, 34).

### factories, version_7 (marrvin, since 2026-12-30)

version_6 from its update 182, with starting armies in half of the games (decided with the user, 2026-12-29); nothing
else changes. In these games, each side has 0 to 50 units more at the start, drawn for each side apart, of the types its
factories build: 22 % of all the games start with 20 units at least and twice the enemy's. The league still plays half of
the games, drawn apart: a quarter of the games of each kind.

Why: version_6 gets the better of its opponent but is slow to finish. On 16 games against its start (normal starts), the
median time from the first domination (20 units at least and twice the enemy's) to the end was 7.5 minutes, 3.4 when every
unit was then made to attack the enemy's commander. Attacks together are rare, so neither the units nor the critic learn
from them: during such an attack, the critic expected 0.47 for a real result of 0.79.

To judge it, on normal starts only (the evaluations and play_games.py leave the armies out): that same time, clearly under
7.5 minutes. If nothing moved after about a hundred updates, stop and give the team a common objective ("general") instead.

## Earlier experiments

- **pawn_curriculum** (stages numbered from 1): 1v1 and 5v5 against Passive reach 90 % victories in ~30 min. 5v5
  against HoldAndFire got stuck avoiding the fight (draws 0, defeats -1). 5 against 1 to 5 AttackNearest (version_1,
  2026-10-22) plateaued at ~80 % for 900 iterations (100 % against 1-2, 35 % against 5: the Pawn fight leaves little
  beyond numbers), entropy drifting up (4.8 → 6.7) at coefficient 0.005. Stage 3 became combined arms (3
  Shellshockers, 5 Stouts, 10 Pawns against 3 to 6 Stouts and 15 to 30 AttackNearest Pawns, until 80 %, entropy
  0.001). Against Pawns only (version_2) the west Stouts won 100 % at once; with east Stouts the stage 2 policy starts
  at 50 %, a scripted attack of the nearest enemy at 70 %. A Shellshocker alone was judged uninteresting (slow shells).
- **Stopping criteria** use `victory_rate_full_window`: on `victory_rate`, stages 2 and 3 of version_2 stopped after
  15 to 30 episodes.
- **The target point**, until 2026-10-25, was RLlib's Gaussian for a Box space, clipped to the map: stage 3 of
  version_3 drifted to a mean of (-4.4, -4.3), standard deviation ~5 (97 % of the draws off the map), hence the entropy
  drifts. Since then a Gaussian squashed into the map (`_BoundedTarget`).
- **combined_arms_self_play_ppo** version_2 (848 iterations, 2026-10-25): the entropy fell steadily, but the draws
  rose to 25-38 % for hours (episodes near the time limit). Hence the commander arena: a commander per side, the game
  ends when one dies (20 scripted games, no draw, ~26 decisions per game).
- **combined_arms_commander_self_play_ppo** (whole-half spawn): version_1 continued version_3 of the rear spawn for
  1565 iterations; nothing changed.

## Lessons kept

- Memory (31 GB, no swap): the desktop takes 7-10 GB. A training of 2 env runners takes ~19 GB at once; a game window
  beside it (3-4 GB) is enough to reach Ray's 95 % and lose workers. Evaluations with `EnvRunner.sample(num_episodes)`
  kept their episodes (~65 kB per agent step): `play_games.py` plays without RLlib for that.
- Batch size: count in agent steps (`count_steps_by` `"agent_steps"`), else it varies with the deaths and episode
  lengths until the GPU (8 GB) runs out.
- The training scripts exit with 0 even when the trial errored: `start_training.sh` looked for "Number of errored
  trials" in the log. Since 2026-12-04, Tune resumes the trial itself (`maximum_trial_failures`) and Ray's memory
  monitor stops at 91 % (`ray_memory_usage_threshold`): no supervisor anymore.
- A team wins or loses together, its dead units too (since 2026-11-05): before, a unit of a losing side was better off
  dead. With `complete_episodes`, a dead unit stays waiting until the end; with `terminate_dead_agents` (critic per
  alliance) it ends at its death and gets its alliance's advantage.
- Checkpoints play from their exported ONNX: the architecture can change in place; the observation is versioned
  instead (1, 2, 3; 3 frozen by a test of the environment).
