# Where things are

Three repositories side by side in the same parent folder, one direction of dependency: this one
depends on the two others, which do not know each other.

| Repository | Holds | Knows |
|---|---|---|
| `Beyond_All_Reason_Environment` | the game as an environment: scenarios, units, engine start, bridge AI, observation, scripted controllers | no reinforcement learning library |
| `Maxalaar_Reinforcement_Learning` | generic training over RLlib: configurations, curriculum, checkpoints, policy export, group critic | no game |
| `Beyond_All_Reason_Reinforcement_Learning` (this one) | the bridge: RLlib adapter, network, victory metric, checkpoint players, experiments | both |

Game code goes to the environment, generic code to the library, the rest here. Everything runs in the conda
environment `Beyond_All_Reason_Reinforcement_Learning` (`./run.sh` activates it), from this repository root.

## This repository

| Path | What |
|---|---|
| `src/beyond_all_reason_reinforcement_learning/ray_multi_agent_environment.py` | `RayMultiAgentEnvironment`: the game as an RLlib `MultiAgentEnv`, one agent per unit; teams played by a checkpoint hidden from RLlib; critic per alliance (`critic_group`, `critic_time`, `terminate_dead_agents`, `critic_observation_once_per_alliance`, `terrain_once_per_alliance`); the game window (`render_mode`) |
| `src/.../architecture/` | `BeyondAllReasonModule` (`beyond_all_reason_module.py`), drawn in [architecture.pdf](architecture.pdf): `entity_encoder.py` (level 1), `alliance_summary.py` and `category_aggregation.py` (level 2), `terrain_encoder.py`, `centralized_critic.py` |
| `src/.../checkpoint_controller.py` | `Checkpoint(path)`: a team played by an exported policy (`policy.onnx`, onnxruntime), with the observation version of its `policy.json` |
| `src/.../victory_callback.py` | victory, defeat and draw rates (`victory_rate_full_window`: 0 until 100 episodes per env runner) |
| `configurations/` | the experiments in use, each defining a variable named like the file: `combined_arms_commander_rear_spawn_self_play_ppo.py` (the 31 GB machine), `..._ppo_large_machine.py` (the same PPO for 40 threads, 188 GB, a 24 GB GPU), `..._appo.py` (APPO with the critic per alliance, on the large machine) |
| `monitoring/curves.py` | the Beyond All Reason curves of the monitoring page (a variable `curves`: name -> function of a result) |
| `legacy/` | not versioned: `legacy/configurations` (the configurations not used anymore) and `legacy/experiments` (their results); see [experiments.md](experiments.md) |
| `scripts/play_games.py` | games between checkpoints, trainings (`version_N`: its latest checkpoint) and scripted controllers, without RLlib; `--swap_sides`, `--game_speed` for the window, `--deterministic` |
| `run.sh` | `./run.sh <script> ...`: python in the conda environment, activated or not |
| `tests/` | `pytest`, without the engine |
| `documentation/` | this file, [experiments.md](experiments.md) (every training and its results), [architecture.pdf](architecture.pdf) (`typst compile documentation/architecture.typ`; `diagram_style.typ` its style) |
| `videos/` | the recordings of `play_games.py` (`"video": true`) |
| `CLAUDE.md` | conventions and decisions, for Claude Code |

## An experiment's folder: `experiments/<configuration name>/` (`legacy/experiments/` for the old ones)

Not versioned (in `.gitignore`).

| Path | What |
|---|---|
| `start_training.sh` | starts the training and keeps it alive: stops it at 91 % RAM (`THRESHOLD`) or on an errored trial, then resumes from the last checkpoint with fresh engines; `TRAINING_PATH=.../version_N` resumes that one, `INITIALIZATION_CHECKPOINT_PATH` starts from given weights. Its cleanup kills **every** `spring-headless`: no evaluation while it restarts |
| `reinforcement_learning/base/version_N/PPO_.../` (`APPO_...`) | one training: `result.json` (one line per iteration), `checkpoint_NNNNNN/` (the 10 latest only), each with `policies/shared_policy/policy.onnx` + `policy.json` |
| `saved_checkpoints/` | copies kept for good: `version_N_checkpoint_NNNNNN_iteration_I` |
| `evaluations/` | logs of `play_games.py` |
| `logs/training_<start>_attempt_<n>.log` | the training's output, one file per resume |
| `logs/training_<start>_restarts.log` | each start, memory stop and errored trial of the supervisor |
| `logs/training_<start>_memory.csv` | every 30 s: RAM used (%) and the engines' memory (GB) |
| `logs/night_checks.md` | reports of the periodic checks (version_1) |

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
| `Maxalaar_Reinforcement_Learning/scripts/` | `reinforcement_learning_training.py`, `continue_reinforcement_learning_training.py`, `curriculum_training.py`, `display_episodes.py`, `export_policies.py` |
| `Maxalaar_Reinforcement_Learning/src/maxalaar_reinforcement_learning/group_critic/` | the critic per group (`configuration.group_critic = True`), one pipeline for PPO and APPO: `group_critic_algorithms.py` (`GroupCriticPPO`, `GroupCriticAPPO`), `group_critic_table.py` (`GroupCriticTable`: the trajectories and the critic table), `group_observation.py` (keys stored once per group, `configuration.group_observation_key_spaces`), then `GroupAdvantageEstimation` + `GroupCriticLearner` (PPO, GAE) or `GroupCriticAPPOLearner` (APPO, V-trace, `group_importance_ratio`), the estimators in `group_estimators.py` |
| `Maxalaar_Reinforcement_Learning/scripts/monitoring.py` | every training of `experiments/` on one page (Trackio, conda environment `Trackio_Interface`, data in `experiments/trackio/`): one project per folder, one run per training version; sections learning, episode, performance, then the project's `monitoring/curves.py` |
| `.../export/policy_export.py` | `policy.onnx` + `policy.json` at each checkpoint (`export_policies_at_checkpoint`) |

Each repository has its own `README.md` and `CLAUDE.md`.
