"""PPO training configuration — combined arms around a commander, in self-play, each side spawned in the rear of
its half: combined_arms_commander_self_play_ppo on the scenario combined_arms_commander_arena_rear_spawn
(spawn_depth 0.5 instead of 1.0), from its weights.

Scenario (beyond_all_reason_environment.scenarios.combined_arms_commander_arena_rear_spawn): the 1v1 arena (flat
1024×1024 elmos, 2 game-minutes), a commander, 3 Shellshockers, 5 Stouts and 10 Pawns per side, each side spawned in
the half of its half nearest its own edge; the game ends when a commander dies.
Everything else as combined_arms_commander_self_play_ppo (see it): Agent() on both sides, one shared policy, a
terminal reward, every command allowed, "fight" for the commander too.

Why: from the rear, the armies have room to form up before the fight, and the draw of the positions weighs less on
who wins. combined_arms_commander_self_play_ppo version_0 at iteration 550, trained with the whole half, won 75 % of
450 games against AttackNearest from the rear (59 % with the whole half): the policy goes on learning where its
manoeuvres count most.
version_0 started from the weights of combined_arms_commander_self_play_ppo version_0 at iteration 550 (2026-10-26:
--initialization_checkpoint_path, a read-only copy of its checkpoint_000110 in
experiments/combined_arms_commander_self_play_ppo/saved_checkpoints/version_0_iteration_550), with the old reward: a
unit dead before the end of the game got no outcome.
version_1 starts from scratch (decided with the user, 2026-11-06), with the team outcome: a whole team wins (+1) or
loses (-1) together, its dead units too, on complete episodes.
version_2 (decided with the user, 2026-11-08): the same game as version_1 (scenario, rewards, PPO), from scratch, with
two changes: the observation version 2 (what a unit is: aircraft, ship, hovercraft, submarine, amphibious; what a weapon
can hit: air, surface, under water; constant here, but there for the scenarios to come) and the level 2 queries made
from the observing unit's token (BeyondAllReasonModule since 2026-11-08). Compared with version_1 against
AttackNearest: iteration 984 of version_1 won 82 of 109 games, 18 of 20 from its ONNX. version_0 and version_1 play
from their exported policies (policies/ in their saved_checkpoints), with the observation version 1.
version_2 broke (2026-11-08): at iteration 614 its critic died in one iteration (explained variance 0.75 -> 0, the same
value ~0 for both teams since, though its observation tells who wins), with no message nor NaN; the actor drifted
after it (target squashed to the map edge, "stop" 77 % of the time: no unit moves, draws). Its 10 kept checkpoints were
all after the death. version_3 (decided with the user, 2026-11-08): version_2 again, unchanged, with every checkpoint
kept, to look at the weights before and after if the critic dies again.
version_3 (5034 iterations, stopped 2026-11-10): its critic stayed at 0.75-0.95, but at checkpoint_001005 it lost to
version_1 at iteration 3507 (40.5 % victories, 53 % defeats in 200 games) and version_0 at iteration 1270 (35 %, 53 %),
though it beat AttackNearest as often as they did (74.5 % of 200 games), with an entropy of -5.7 against -1.8 for both.
Trained after on the whole half (combined_arms_commander_self_play_ppo version_1), it did not change.
version_4 (decided with the user, 2026-11-28): the same game, from scratch, on the observation version 3 and the
alliance architecture (documentation/architecture.pdf): is_vital, the counts of every list, each enemy alliance
apart, one token per alliance, the critic seen from no unit and called once per alliance (Maxalaar_Reinforcement_
Learning's group_critic: GAE on the alliance's trajectory, every unit getting its alliance's advantage). A dead unit is
terminated at once (terminate_dead_agents), so the batches no longer need complete episodes: truncate_episodes, of a
fixed size. The critic's observation goes once per alliance in the infos (critic_observation_once_per_alliance).
What to watch: the draw rate and the episode length (armies further apart, longer episodes), the entropy (about -1.9 at
the end of version_0). The self-play victory rate says nothing of the level: evaluate against AttackNearest (version_0
at iteration 1270: 75.8 % of 817 games) with scripts/play_games.py. No stopping criterion: stopped by
hand.

Usage (from this repository root): a new version, from scratch or from given weights,
    python ../Maxalaar_Reinforcement_Learning/scripts/reinforcement_learning_training.py \
        --experimentation_configuration_file configurations/combined_arms_commander_rear_spawn_self_play_ppo.py \
        [--initialization_checkpoint_path <checkpoint>]
or the resume of a version:
    python ../Maxalaar_Reinforcement_Learning/scripts/continue_reinforcement_learning_training.py \
        --experimentation_configuration_file configurations/combined_arms_commander_rear_spawn_self_play_ppo.py \
        --reinforcement_learning_path experiments/combined_arms_commander_rear_spawn_self_play_ppo/reinforcement_learning/base/version_N
"""

import torch.nn as nn
from beyond_all_reason_environment import (
    ActionConfiguration,
    Agent,
    GameConfiguration,
    ObservationConfiguration,
    ReinforcementLearningEnvironmentConfiguration,
    RewardWeights,
)
from beyond_all_reason_environment.scenarios import combined_arms_commander_arena_rear_spawn
from maxalaar_reinforcement_learning.configuration.experimentation_configuration import ExperimentationConfiguration

from beyond_all_reason_reinforcement_learning.architecture.beyond_all_reason_module import BeyondAllReasonModule
from beyond_all_reason_reinforcement_learning.ray_multi_agent_environment import (
    critic_observation_space,
    group_observation_key_spaces,
)
from beyond_all_reason_reinforcement_learning.victory_callback import VictoryCallback

environment_configuration = ReinforcementLearningEnvironmentConfiguration(
    game=GameConfiguration(scenario=combined_arms_commander_arena_rear_spawn, controllers=[Agent(), Agent()]),
    # Version 3 since version_4 of this training; version_2 and version_3 saw the version 2, version_0 and version_1
    # the version 1.
    observation=ObservationConfiguration(maximum_weapons_per_unit=1, version=3),
    action=ActionConfiguration(),
    rewards=RewardWeights(damage_dealt=0.0, damage_received=0.0, kill=0.0, victory=1.0, defeat=-1.0),
)

combined_arms_commander_rear_spawn_self_play_ppo = ExperimentationConfiguration(
    experimentation_name="combined_arms_commander_rear_spawn_self_play_ppo",
    environment_name="beyond_all_reason_reinforcement_learning.ray_multi_agent_environment.RayMultiAgentEnvironment",
    environment_configuration={
        "configuration": environment_configuration,
        # The critic per alliance (version_4): a dead unit ends at once, its last action getting its alliance's
        # advantage; the critic's observation once per alliance, out of the units' observations.
        "terminate_dead_agents": True,
        "critic_observation_once_per_alliance": True,
        # The terrain once per alliance too (since 2026-11-29, version_4 at iteration 2350): stored in the critic's
        # observation only, put back for the policy by the library (configuration.group_observation_key_spaces).
        "terrain_once_per_alliance": True,
    },
)

# The reinforcement learning part, under a short name.
configuration = combined_arms_commander_rear_spawn_self_play_ppo.reinforcement_learning_configuration

# ── Architecture ──────────────────────────────────────────────────────────────
configuration.architecture = BeyondAllReasonModule
configuration.architecture_configuration = {
    # Actor
    "d_level1": 64,
    "d_level2": 64,
    "d_level3": 64,
    "entity_projector_hidden_sizes": [64],
    "weapon_projector_hidden_sizes": [32],
    "number_entity_attention_heads": 1,
    "number_category_attention_heads": 1,
    # The queries of each list, made from the observing unit's token (since version_2 of this training).
    "number_queries_per_category": 1,
    "category_query_hidden_sizes": [64],
    # One token per alliance from its lists and its counts (since version_4).
    "alliance_summary_hidden_sizes": [64],
    "number_global_attention_heads": 1,
    "number_global_attention_layers": 1,
    "global_feedforward_size": 128,
    "context_projector_hidden_sizes": [],
    "terrain_cnn_channels": [16, 32, 32],
    "action_hidden_sizes": [64, 32],
    "activation_function_class": nn.ReLU,
    # Centralized critic
    "critic_d": 64,
    "critic_entity_projector_hidden_sizes": [64],
    "critic_weapon_projector_hidden_sizes": [32],
    "critic_number_entity_attention_heads": 1,
    "critic_number_category_attention_heads": 1,
    "critic_number_queries_per_category": 1,
    "critic_alliance_summary_hidden_sizes": [64],
    "critic_number_global_attention_heads": 1,
    "critic_number_global_attention_layers": 1,
    "critic_global_feedforward_size": 128,
    "critic_context_projector_hidden_sizes": [],
    "critic_terrain_cnn_channels": [16, 32, 32],
    # The critic's observation, apart from the units' (critic_observation_once_per_alliance).
    "critic_observation_space": critic_observation_space(environment_configuration),
}

# ── Ray: an object store of 3 GB (/dev/shm); Ray's default, 30 % of the RAM, let it grow +0.5 GB/hour ────────
combined_arms_commander_rear_spawn_self_play_ppo.ray_object_store_memory = 3 * 1024**3
# Ray's memory monitor kills a worker beyond 91 % of the machine's memory (the desktop included; Ray's default 95 %
# let the machine saturate): RLlib restarts a killed environment runner (its engines die with it), Tune resumes a
# killed trial from its last checkpoint (maximum_trial_failures). The engines leak ~0.25 GB/h.
combined_arms_commander_rear_spawn_self_play_ppo.ray_memory_usage_threshold = 0.91

# ── Multi-agent: 38 agents per episode (19 per side), shared policy ───────────────────────────
configuration.is_multi_agents = True
configuration.policies = {"shared_policy"}
configuration.policy_mapping_function = lambda agent_id, episode, **kwargs: "shared_policy"

# ── Environment ───────────────────────────────────────────────────────────────
configuration.disable_environment_checking = True
configuration.normalize_actions = False
configuration.flatten_observations = False
configuration.compress_observations = False

# ── PPO hyperparameters ───────────────────────────────────────────────────────
configuration.training_name = "base"
configuration.gamma = 0.995
configuration.lambda_gae = 0.95
configuration.learning_rate = 3e-4
configuration.gradient_clip = 0.5
configuration.clip_policy_parameter = 0.2
# 0.005 let the entropy drift up in five_versus_one_to_five_attack_nearest_ppo (4.8 -> 6.7 over 3 hours).
configuration.entropy_coefficient = 0.001
configuration.value_function_loss_coefficient = 1.0
configuration.number_epochs = 10
# The critic per alliance (since version_4): the advantages and the value loss once per alliance and time step.
configuration.group_critic = True
# The keys the environment leaves to the critic's observation of the alliance (terrain_once_per_alliance).
configuration.group_observation_key_spaces = group_observation_key_spaces(environment_configuration)
# Cut episodes (since version_4): a dead unit ends at once (terminate_dead_agents) with its alliance's advantage, and a
# cut game is bootstrapped with its alliance's value. Batches of 12288 agent steps, a fixed size (up to version_3:
# complete episodes, 12288 plus up to a game per env runner, as a dead unit's last action waited for the end of the
# game). 20387 agent steps ran the learner out of GPU memory (8 GB) on 2026-10-25.
configuration.count_steps_by = "agent_steps"
configuration.batch_mode = "truncate_episodes"
configuration.rollout_fragment_length = "auto"
configuration.train_batch_size = 12288
configuration.minibatch_size = 512
configuration.sample_timeout_s = 180

# ── Resources ─────────────────────────────────────────────────────────────────
# Each engine process uses ~2.3 CPU cores and ~4.7 GB RAM.
# 3 runners: ~14 GB RAM, ~7 cores for engines. 4 runners (~19 GB) froze the 31 GB machine (no swap) on 2026-10-18.
# 2 runners: with 3, the 36 agents took the machine over 88 % RAM within a minute (2026-10-25), before any iteration.
configuration.number_environment_runners = 2
configuration.number_cpus_per_environment_runners = 3
configuration.number_gpus_per_environment_runners = 0
configuration.number_learners = 1
configuration.number_cpus_per_learner = 1
configuration.number_gpus_per_learner = 1

# ── Evaluation ────────────────────────────────────────────────────────────────
configuration.evaluation_interval = None

# ── No stopping criterion: stopped by hand ───────────────────────────────────
# VictoryCallback still reports the rates (seen from one side) and the draws.
configuration.callback = VictoryCallback
configuration.stopping_criterion = None

# ── Checkpoints: all of them since version_3 (11 MB each; version_2 kept the 10 latest) ─────────
# Every 5 iterations: a restart for the RAM loses at most 5.
configuration.checkpoint_frequency = 5
# Tune resumes the trial from its last checkpoint after a failure (a worker killed for the memory, an engine lost),
# up to 100 times over the whole training.
configuration.maximum_trial_failures = 100
# Each checkpoint with its policy exported to ONNX, playable whatever the code becomes (Checkpoint).
configuration.export_policies_at_checkpoint = True
configuration.number_checkpoint_to_keep = None
configuration.checkpoint_score_attribute = None
# display_episodes.py shows the latest checkpoint (it needs a metric to choose one).
combined_arms_commander_rear_spawn_self_play_ppo.display_episodes_configuration.checkpoint_score_attribute = (
    "training_iteration"
)
combined_arms_commander_rear_spawn_self_play_ppo.display_episodes_configuration.checkpoint_score_order = "max"
