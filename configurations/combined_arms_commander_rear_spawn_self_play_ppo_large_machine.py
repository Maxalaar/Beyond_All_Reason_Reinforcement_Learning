"""PPO training configuration — combined_arms_commander_rear_spawn_self_play_ppo (see it: its version_4, the
observation version 3 and the critic per alliance) sized for a larger machine: 40 threads, 188 GB of RAM, a 24 GB GPU.

The same game, architecture, rewards and PPO; only what follows changes (decided with the user, 2026-12-02):
- 12 env runners instead of 2 (3 threads each);
- batches of 49152 agent steps instead of 12288, minibatches of 2048 instead of 512 (the same 240 gradient steps per
  iteration: each step on 4 times more data);
- a Ray object store of 16 GB instead of 3;
- a checkpoint every 10 iterations instead of 5.
The terrain once per alliance as there (terrain_once_per_alliance, since 2026-12-03): the measures below and in the
comments were made without it.
On the 31 GB machine, an iteration took ~80 s: ~45 s of sampling with 2 runners, ~30 s of learning.

Usage (from this repository root):
    python ../Maxalaar_Reinforcement_Learning/scripts/reinforcement_learning_training.py \
        --experimentation_configuration_file configurations/combined_arms_commander_rear_spawn_self_play_ppo_large_machine.py \
        [--initialization_checkpoint_path <checkpoint>]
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
    observation=ObservationConfiguration(maximum_weapons_per_unit=1, version=3),
    action=ActionConfiguration(),
    rewards=RewardWeights(damage_dealt=0.0, damage_received=0.0, kill=0.0, victory=1.0, defeat=-1.0),
)

combined_arms_commander_rear_spawn_self_play_ppo_large_machine = ExperimentationConfiguration(
    experimentation_name="combined_arms_commander_rear_spawn_self_play_ppo_large_machine",
    environment_name="beyond_all_reason_reinforcement_learning.ray_multi_agent_environment.RayMultiAgentEnvironment",
    environment_configuration={
        "configuration": environment_configuration,
        # The critic per alliance: a dead unit ends at once, its last action getting its alliance's
        # advantage; the critic's observation once per alliance, out of the units' observations.
        "terminate_dead_agents": True,
        "critic_observation_once_per_alliance": True,
        # The terrain once per alliance too: stored in the critic's observation only, put back for the policy by the
        # library (configuration.group_observation_key_spaces).
        "terrain_once_per_alliance": True,
    },
)

# The reinforcement learning part, under a short name.
configuration = combined_arms_commander_rear_spawn_self_play_ppo_large_machine.reinforcement_learning_configuration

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
    # The queries of each list, made from the observing unit's token.
    "number_queries_per_category": 1,
    "category_query_hidden_sizes": [64],
    # One token per alliance from its lists and its counts.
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

# ── Ray: an object store of 16 GB (/dev/shm, 95 GB here); capped, as Ray's default (30 % of the RAM) let it grow ──
combined_arms_commander_rear_spawn_self_play_ppo_large_machine.ray_object_store_memory = 16 * 1024**3
# Ray's memory monitor kills a worker beyond 91 % of the machine's memory (the desktop included; Ray's default 95 %
# let the machine saturate): RLlib restarts a killed environment runner (its engines die with it), Tune resumes a
# killed trial from its last checkpoint (maximum_trial_failures). The engines leak ~0.25 GB/h.
combined_arms_commander_rear_spawn_self_play_ppo_large_machine.ray_memory_usage_threshold = 0.91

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
# The critic per alliance: the advantages and the value loss once per alliance and time step.
configuration.group_critic = True
# The keys the environment leaves to the critic's observation of the alliance (terrain_once_per_alliance).
configuration.group_observation_key_spaces = group_observation_key_spaces(environment_configuration)
# Cut episodes: a dead unit ends at once (terminate_dead_agents) with its alliance's advantage, and a cut game is
# bootstrapped with its alliance's value. Batches of 49152 agent steps, a fixed size: 4 times
# combined_arms_commander_rear_spawn_self_play_ppo's 12288 (36864 took 7.6 GB of the GPU's 24, 2026-12-02).
# Minibatches 4 times larger too: the same 240 gradient steps per iteration (49152 / 2048 * 10 epochs). The update's
# time follows the gradient steps more than the batch (240 steps: 24576 agent steps ~44 s, 36864 ~55 s), during which
# a cut game's engine waits for its next action: the environment's HangTimeout (600 s since 2026-12-02; 60 s before,
# which stopped the engines at the update plus the checkpoint) allows it.
configuration.count_steps_by = "agent_steps"
configuration.batch_mode = "truncate_episodes"
configuration.rollout_fragment_length = "auto"
configuration.train_batch_size = 49152
configuration.minibatch_size = 2048
configuration.sample_timeout_s = 180

# ── Resources ─────────────────────────────────────────────────────────────────
# For a machine of 40 threads (2 Xeon Silver 4114, 20 cores at 2.2 GHz), 188 GB of RAM and a 24 GB GPU (Quadro
# P6000). 8 runners took 58 GB of RAM with the desktop and a load of 9 to 14 of the 40 threads (2026-12-02): 12.
# Since the engines run with one worker thread (WorkerThreadCount 2, Beyond_All_Reason_Environment's match.py,
# 2026-12-04), an environment takes ~2 threads (its engine and its runner's Python): 20 to 24 engines gave the most
# agent steps per second (5340), 28 and 32 fewer. Outside the simulation, ~3 threads: the learner (1.1 core in its
# update), the algorithm actor (the episodes serialized to the learner) and Ray's processes: (40 - 3) / 2 -> 18.
configuration.number_environment_runners = 18
configuration.number_cpus_per_environment_runners = 2
configuration.number_gpus_per_environment_runners = 0
configuration.number_learners = 1
# 3 CPUs changed nothing (2026-12-02): the learner's work on CPU (the advantages per alliance) is sequential Python,
# it never used more than 1.1 core; its update took 67 s against 66 s with 1.
configuration.number_cpus_per_learner = 1
configuration.number_gpus_per_learner = 1

# ── Evaluation ────────────────────────────────────────────────────────────────
configuration.evaluation_interval = None

# ── No stopping criterion: stopped by hand ───────────────────────────────────
# VictoryCallback still reports the rates (seen from one side) and the draws.
configuration.callback = VictoryCallback
configuration.stopping_criterion = None

# ── Checkpoints: the 10 latest (11-13 MB each) ───────────────────────────────
# Every 10 iterations: no restart for the RAM is expected here, and a checkpoint with its ONNX export takes ~15 s.
configuration.checkpoint_frequency = 10
# Tune resumes the trial from its last checkpoint after a failure (a worker killed for the memory, an engine lost),
# up to 5 times over the whole training: version_0 diverged, and its 100 restarts from the same broken checkpoint each
# diverged again (training.log 11 GB, 2026-12-07).
configuration.maximum_trial_failures = 5
# Each checkpoint with its policy exported to ONNX, playable whatever the code becomes (Checkpoint).
configuration.export_policies_at_checkpoint = True
configuration.number_checkpoint_to_keep = 10
configuration.checkpoint_score_attribute = None
# display_episodes.py shows the latest checkpoint (it needs a metric to choose one).
combined_arms_commander_rear_spawn_self_play_ppo_large_machine.display_episodes_configuration.checkpoint_score_attribute = (
    "training_iteration"
)
combined_arms_commander_rear_spawn_self_play_ppo_large_machine.display_episodes_configuration.checkpoint_score_order = "max"
