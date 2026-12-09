"""APPO training configuration — combined_arms_commander_rear_spawn_self_play_ppo_large_machine (see it: the same game,
architecture, rewards and machine) trained with APPO, with the critic per alliance (decided with the user, 2026-12-02).

Why: with PPO, sampling and learning take turns: the engines wait through the update (~66 s of ~107 s per iteration,
2026-12-02) and the GPU through the sampling (~43 s), and ~13 s more go to gathering the episodes on one core. APPO
(RLlib's asynchronous PPO, IMPACT) samples while it learns, on episodes a few updates old: V-trace corrects their
delay, its aggregator actors turn the episodes into batches apart from the learner.

The critic per alliance, the same pipeline as PPO's (Maxalaar_Reinforcement_Learning, group_critic/, since
2026-12-03): the same environment options (terminate_dead_agents, the critic's observation and the terrain once per
alliance), the same critic table, the advantages standardized as PPO's. V-trace runs once per alliance and time step,
an alliance's importance ratio is its joint action's (the product of its units' ratios), each unit gets its alliance's
advantage, a dead unit too. Differences with the PPO training:
- no lambda (V-trace's traces are the truncated ratios), no epochs: each batch is used
  circular_buffer_iterations_per_batch times;
- the module has a target network (a delayed copy of the actor, the policy V-trace corrects towards).
version_0 (2026-12-03, before the common pipeline: the critic on the units' observations, no standardization) ended
with both commanders sent to one corner of the map whatever their side, team 0 winning 95 % of its games.
What to watch, besides PPO's: learners/shared_policy/group_rho_truncated_fraction (the ratios V-trace truncates: an
alliance's is a product of up to 19 ratios) and vf_explained_var.

Usage (from this repository root):
    python ../Maxalaar_Reinforcement_Learning/scripts/reinforcement_learning_training.py \
        --experimentation_configuration_file configurations/combined_arms_commander_rear_spawn_self_play_appo.py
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

combined_arms_commander_rear_spawn_self_play_appo = ExperimentationConfiguration(
    experimentation_name="combined_arms_commander_rear_spawn_self_play_appo",
    environment_name="beyond_all_reason_reinforcement_learning.ray_multi_agent_environment.RayMultiAgentEnvironment",
    environment_configuration={
        "configuration": environment_configuration,
        # The critic per alliance, as the PPO training: a dead unit ends at once, its last action getting its
        # alliance's advantage; the critic's observation once per alliance, out of the units' observations.
        "terminate_dead_agents": True,
        "critic_observation_once_per_alliance": True,
        # The terrain once per alliance too: stored in the critic's observation only, put back for the policy by the
        # library (configuration.group_observation_key_spaces).
        "terrain_once_per_alliance": True,
    },
)

# The reinforcement learning part, under a short name.
configuration = combined_arms_commander_rear_spawn_self_play_appo.reinforcement_learning_configuration
configuration.algorithm_name = "APPO"

# ── Architecture: as the PPO training ─────────────────────────────────────────────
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
    "number_queries_per_category": 1,
    "category_query_hidden_sizes": [64],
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

# ── Ray: an object store of 16 GB (/dev/shm, 95 GB here) ─────────────────────────────────────────
combined_arms_commander_rear_spawn_self_play_appo.ray_object_store_memory = 16 * 1024**3
# Ray's memory monitor kills a worker beyond 91 % of the machine's memory (the desktop included; Ray's default 95 %
# let the machine saturate): RLlib restarts a killed environment runner (its engines die with it), Tune resumes a
# killed trial from its last checkpoint (maximum_trial_failures). The engines leak ~0.25 GB/h.
combined_arms_commander_rear_spawn_self_play_appo.ray_memory_usage_threshold = 0.91

# ── Multi-agent: 38 agents per episode (19 per side), shared policy ───────────────────────────
configuration.is_multi_agents = True
configuration.policies = {"shared_policy"}
configuration.policy_mapping_function = lambda agent_id, episode, **kwargs: "shared_policy"

# ── Environment ───────────────────────────────────────────────────────────────
configuration.disable_environment_checking = True
configuration.normalize_actions = False
configuration.flatten_observations = False
configuration.compress_observations = False

# ── APPO hyperparameters ──────────────────────────────────────────────────────
configuration.training_name = "base"
configuration.gamma = 0.995
configuration.learning_rate = 3e-4
configuration.gradient_clip = 0.5
configuration.clip_policy_parameter = 0.2
configuration.entropy_coefficient = 0.001
# The value loss is 0.5 * (V - vs)², as RLlib's: 2.0 gives the critic PPO's weight (1.0 * (V - target)²). RLlib's
# default, 0.5, weighed it 4 times less: version_2's critic explained ~0.5 of the returns' variance in its first hours
# (PPO version_4: 0.95), its squared error ~25 times PPO's (2026-12-04).
configuration.value_function_loss_coefficient = 2.0
configuration.group_critic = True
# The keys the environment leaves to the critic's observation of the alliance (terrain_once_per_alliance).
configuration.group_observation_key_spaces = group_observation_key_spaces(environment_configuration)
configuration.group_critic_standardize_advantages = True
configuration.group_importance_ratio = "product"
# Each batch learned from 4 times, from a buffer of 8; the target network follows every 2 * 8 * 4 batches (about as
# often in time as with 2). Version_1 used 2: its learner waited for batches ~70 % of the time (GPU at 20-37 %), so
# twice the gradient steps cost no sampling; watch the importance ratios (group_absolute_log_rho_mean), which grow
# as a batch is learned from longer after it was sampled.
configuration.use_circular_buffer = True
configuration.circular_buffer_number_batches = 8
configuration.circular_buffer_iterations_per_batch = 4
configuration.target_network_update_frequency = 2
configuration.tau = 1.0
# Fragments of 1024 agent steps (~27 time steps of 38 units) per env runner, batches of 4096: an update every ~4 s of
# sampling (PPO sampled ~1100 agent steps per second with 12 runners).
configuration.count_steps_by = "agent_steps"
configuration.batch_mode = "truncate_episodes"
configuration.rollout_fragment_length = 1024
configuration.train_batch_size = 4096
configuration.sample_timeout_s = 180

# ── Resources ─────────────────────────────────────────────────────────────────
# Measured on this machine (40 threads = 20 cores, 188 GB, a 24 GB GPU), ~7 minutes each, 2026-12-03, in agent steps
# sampled per second (PPO, 12 runners: ~415), before the terrain and the critic's observation once per alliance:
#     12 runners                                     1000   (30 of 40 threads)
#     16 runners                                     1125   (34)
#     20 runners                                     1020   (36: the runners' Python starves)
#     12 runners, 2 games each                       1058   (29, 121 GB)
#     12 runners, 2 games each, inference on GPU     1137   (27, 129 GB)
#     16 runners, inference on GPU                   1202   (33, 98 GB)    <- this one
# The sampling is the limit (the learner waits for data; the GPU is idle most of the time): each runner's Python (the
# observations, the inference) takes a core as its engine takes ~1.1. Inference on the GPU frees ~2 cores. The GPU
# shares are Ray's bookkeeping (the GPU is shared): 16 * 0.04 + 0.2 < 1.
configuration.number_environment_runners = 16
configuration.number_cpus_per_environment_runners = 2
configuration.number_gpus_per_environment_runners = 0.04
configuration.number_learners = 1
configuration.number_cpus_per_learner = 1
configuration.number_gpus_per_learner = 0.2
configuration.number_aggregator_actors_per_learner = 2

# ── Evaluation ────────────────────────────────────────────────────────────────
configuration.evaluation_interval = None

# ── No stopping criterion: stopped by hand ───────────────────────────────────
configuration.callback = VictoryCallback
configuration.stopping_criterion = None

# ── Checkpoints: the 10 latest ────────────────────────────────────────────────
# An APPO iteration lasts ~10 s (RLlib's min_time_s_per_iteration): every 60 iterations, ~10 minutes.
configuration.checkpoint_frequency = 60
# Tune resumes the trial from its last checkpoint after a failure (a worker killed for the memory, an engine lost),
# up to 100 times over the whole training.
configuration.maximum_trial_failures = 100
configuration.export_policies_at_checkpoint = True
configuration.number_checkpoint_to_keep = 10
configuration.checkpoint_score_attribute = None
combined_arms_commander_rear_spawn_self_play_appo.display_episodes_configuration.checkpoint_score_attribute = (
    "training_iteration"
)
combined_arms_commander_rear_spawn_self_play_appo.display_episodes_configuration.checkpoint_score_order = "max"
