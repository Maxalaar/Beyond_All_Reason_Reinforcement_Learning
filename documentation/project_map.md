# Where things are

Three repositories side by side in the same parent folder, one direction of dependency: this one
depends on the two others, which do not know each other.

| Repository | Holds | Knows |
|---|---|---|
| `Beyond_All_Reason_Environment` | the game as an environment: scenarios, units, engine start, bridge AI, observation, scripted controllers | no reinforcement learning library |
| `Maxalaar_Reinforcement_Learning` | generic training over RLlib: configurations, checkpoints, policy export, group critic | no game |
| `Beyond_All_Reason_Reinforcement_Learning` (this one) | the bridge: RLlib adapter, network, victory metric, checkpoint players, experiments | both |

Game code goes to the environment, generic code to the library, the rest here. Everything runs in the conda
environment `Beyond_All_Reason_Reinforcement_Learning` (`./run.sh` activates it), from this repository root.

## This repository

| Path | What |
|---|---|
| `src/beyond_all_reason_reinforcement_learning/ray_multi_agent_environment.py` | `RayMultiAgentEnvironment`: the game as an RLlib `MultiAgentEnv`, one agent per unit; teams played by a checkpoint hidden from RLlib; critic per alliance (`critic_group`, `critic_time`, `terminate_dead_agents`, `critic_observation_once_per_alliance`, `terrain_once_per_alliance`); the game window (`render_mode`) |
| `src/.../architecture/` | `BeyondAllReasonModule` (`beyond_all_reason_module.py`), drawn in [architecture.pdf](architecture.pdf): `entity_encoder.py` (level 1), `alliance_summary.py` and `category_aggregation.py` (level 2), `terrain_encoder.py`, `centralized_critic.py`; `BeyondAllReasonCritic` (`beyond_all_reason_critic.py`): the critic as a module of its own, one for several policies |
| `src/.../policies.py` | Who plays which policy when the commander has its own: `commander_policy`, `unit_policy`, the mapping by the agent's name |
| `src/.../checkpoint_controller.py` | `Checkpoint(path)`: a team played by an exported policy (`policy.onnx`, onnxruntime), with the observation version of its `policy.json`; the ONNX gives the action itself (deterministic); with two policies, the commander gets its own, and an older checkpoint's only policy plays every unit |
| `src/.../victory_callback.py` | victory, defeat and draw rates (`victory_rate_full_window`: 0 until 100 episodes per env runner); draws and length of the games by the way they started (`normal_start`, `starting_armies`, `twice_the_army`) |
| `configurations/` | the experiments in use, each defining a variable named like the file: `rear_spawn_self_play.py` (PPO for 40 threads, 188 GB, a 24 GB GPU: marrvin), `rear_spawn_self_play_ppo.py` (the same PPO for the 31 GB machine), `rear_spawn_self_play_appo.py` (APPO with the critic per alliance, on marrvin), `large_arena_self_play.py` (from rear_spawn_self_play, on the large arena), `combined_arms_commander_large_arena_league_ppo_large_machine.py` (the large arena with a league; its long name kept while it trains, see experiments.md). Short names since 2026-12-21: no `combined_arms_commander_` (every one has it), PPO and marrvin by default; an experiment's folder in experiments/ has its configuration's name |
| `monitoring/curves.py` | the Beyond All Reason curves of the monitoring page (a variable `curves`: name -> function of a result) |
| `legacy/` | not versioned: `legacy/configurations` (the configurations not used anymore) and `legacy/experiments` (their results); see [experiments.md](experiments.md) |
| `scripts/play_games.py` | games between checkpoints, trainings (`version_N`: its latest checkpoint) and scripted controllers, without RLlib; `--swap_sides`, `--game_speed` for the window, `--starting_armies` to keep the armies of the training's scenario (left out otherwise); a checkpoint plays its most likely action |
| `run.sh` | `./run.sh <script> ...`: python in the conda environment, activated or not |
| `tests/` | `pytest`, without the engine |
| `documentation/` | this file, [installation.md](installation.md), [experiments.md](experiments.md) (every training and its results), [architecture.pdf](architecture.pdf) (`typst compile documentation/architecture.typ`; `diagram_style.typ` its style) |
| `videos/` | the recordings of `play_games.py` (`"video": true`) |
| `CLAUDE.md` | conventions and decisions, for Claude Code |

## An experiment's folder: `experiments/<machine>/<configuration name>/` (`legacy/experiments/` for the old ones)

The machine: its host name in lower case (`marrvin`, `ultralisk`); another machine's folder comes from Hugging Face.

Not versioned (in `.gitignore`).

| Path | What |
|---|---|
| `base/version_N/` | **one training, everything of it**: the folders below |
| `version_N/training/` | its configurations (`*.yaml`), Tune's state (`experiment_state-*.json`, `tuner.pkl`), its league (`league/`) and RLlib's trial |
| `version_N/training/PPO_.../` (`APPO_...`) | RLlib's trial: `result.json` (one line per iteration, the memory in `perf/ram_util_percent`), `error.txt` (each failure Tune resumed from, dated), `checkpoint_NNNNNN/` (the 10 latest: `number_checkpoint_to_keep`), each with `policies/shared_policy/policy.onnx` + `policy.json` |
| `version_N/evaluations/` | logs of `play_games.py` on this training's checkpoints |

This is the library's layout since 2026-12-21. The trainings started before are in `reinforcement_learning/base/version_N/`,
with what is now in `training/` directly in it; they stay there, and `play_games.py` reads both. The two are numbered
apart: a configuration's first training in the new layout is `version_0` again, whatever the older ones.

## The two other repositories

| Path | What |
|---|---|
| `Beyond_All_Reason_Environment/src/beyond_all_reason_environment/reinforcement_learning_environment.py` | `ReinforcementLearningEnvironment`: engine, bridge AI connection, observation (versions 1 to 3), actions, rewards |
| `.../reinforcement_learning_environment_configuration.py` | `ObservationConfiguration` (`version`, maxima per list, `maximum_enemy_alliances`) |
| `.../scenarios/`, `scenario.py`, `units.py` | the scenarios' catalogue, the unit names (`units.armada.commander` = armcom) |
| `.../controllers.py` | scripted teams: `Passive`, `HoldAndFire`, `AttackNearest`, ... |
| `.../engine_configuration.py` | `games_before_engine_restart` (5000: the engines' heap grows), graphics |
| `.../bridge_ai/`, `.../lua/` | the engine's side: the bridge AI (C) and the widgets |
| `Beyond_All_Reason_Environment/scripts/` | `download_game_data.py` (engine, game, maps into `game_data/`), `run.py` (scripted games, replays) |
| `Beyond_All_Reason_Environment/tests/data/observation_version_3.npz` | freezes observation version 3 |
| `Maxalaar_Reinforcement_Learning/scripts/` | `train.py`, `continue_training.py`, `display_episodes.py`, `export_policies.py` |
| `Maxalaar_Reinforcement_Learning/src/maxalaar_reinforcement_learning/group_critic/` | the critic per group (`configuration.group_critic = True`), one pipeline for PPO and APPO: `group_critic_algorithms.py` (`GroupCriticPPO`, `GroupCriticAPPO`), `group_critic_table.py` (`GroupCriticTable`: the trajectories and the critic table), `group_observation.py` (keys stored once per group, `configuration.group_observation_key_spaces`), then `GroupAdvantageEstimation` + `GroupCriticLearner` (PPO, GAE) or `GroupCriticAPPOLearner` (APPO, V-trace, `group_importance_ratio`), the estimators in `group_estimators.py` |
| `Maxalaar_Reinforcement_Learning/scripts/synchronize.py` | every 10 minutes (`--once`: one time): `experiments/` shared between machines through a private Hugging Face dataset (`<account>/<project folder>_experiments`): result.json, progress.csv, error.txt, params.json, *.yaml, `checkpoint_*/policies/`, `evaluations/`; the layout of `experiments/`, one folder per machine: this one's sent, the others' received; Hugging Face keeps the policies of the checkpoints Tune deletes. Then the curves of this machine's trainings to Weights & Biases (private project named like the folder), the same as `monitoring.py`'s |
| `Maxalaar_Reinforcement_Learning/scripts/monitoring.py` | every training of `experiments/` on one page here, in TensorBoard; only the chosen curves (the library's `monitoring/curves.py`), written into `~/.cache/maxalaar_reinforcement_learning/monitoring/<project folder>/logs/` (result.json, or progress.csv when it holds more); one run per training version; sections 1_learning, 2_environment, 3_performance, with the project's `monitoring/curves.py`; and this machine's processor, memory and graphics processors every 5 s (run `machine/<host>`, section 4_machine, kept between launches, never sent) |
| `.../export/policy_export.py` | `policy.onnx` + `policy.json` at each checkpoint (`export_policies_at_checkpoint`); ncnn too if asked (`export/ncnn_format.py`, not for this project's module: its masks have no ncnn layer) |

Each repository has its own `README.md` and `CLAUDE.md`.
