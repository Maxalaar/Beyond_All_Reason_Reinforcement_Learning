"""PPO training configuration — combined arms around a commander, with factories: no starting army, the units arrive
from the factories during the whole game, the bases are drawn at random (combined_arms_commander_factories). Self-play
and a league (decided with the user, 2026-12-22).

Why: in the large arena, everything was decided in one clash of 57 units a side, and an update learnt from ~14 games
only, their steps used 10 times. Here units arriving all along the game leave choices, no side of the map is the same
from a game to the next, and an update has 4 times more steps, used 3 times.

Long games since version_3 (20 to 30 minutes): of the games of 6 to 12 minutes, 80 % were draws in version_2, ~3 games
per update had a winner. version_3 played against AttackNearest only, stopped within the hour: the start already won 84 %
of the long games, little was left to learn from it.

Many more games per update since version_5 (the user's ideas, 2026-12-25): version_4 learnt nothing in 160 updates, 5 to
6 finished games in each. A decision every 3 seconds instead of 1, and one unit in 5 learns (every unit plays).

A policy for the commander since version_6 (the user's idea, 2026-12-27): in version_5, it went and fought the enemy's
commander as any unit would. Both policies start as copies of version_5's, with one critic for the whole team.

Starting armies in half of the games since version_7 (decided with the user, 2026-12-29): version_6 got the better of its
opponent but was slow to finish (7.5 minutes from twice the enemy's units to the end, 3.4 when all were made to attack);
attacks together are rare, so neither the units nor the critic learn from them. With 0 to 50 units a side drawn apart,
2 games in 10 start with 20 units at least and twice the enemy's. The other half starts as before, the evaluations too.

The reward is the victory or the defeat only, the same for the whole team (the user's choice).

Usage (from this repository root):
    python ../Maxalaar_Reinforcement_Learning/scripts/train.py \
        --experimentation_configuration_file configurations/factories.py
"""

from dataclasses import replace
from pathlib import Path

import torch.nn as nn
from beyond_all_reason_environment import (
    ActionConfiguration,
    Agent,
    GameConfiguration,
    ObservationConfiguration,
    ReinforcementLearningEnvironmentConfiguration,
    RewardWeights,
    StartingArmies,
)
from beyond_all_reason_environment.scenarios import combined_arms_commander_factories
from maxalaar_reinforcement_learning.configuration.experimentation_configuration import ExperimentationConfiguration
from maxalaar_reinforcement_learning.configuration.league_configuration import LeagueConfiguration
from maxalaar_reinforcement_learning.evaluation.play_against_initial_policy import play_against_initial_policy

from beyond_all_reason_reinforcement_learning.architecture.beyond_all_reason_critic import BeyondAllReasonCritic
from beyond_all_reason_reinforcement_learning.architecture.beyond_all_reason_module import BeyondAllReasonModule
from beyond_all_reason_reinforcement_learning.policies import ROLE_POLICIES, policy_mapping
from beyond_all_reason_reinforcement_learning.ray_multi_agent_environment import (
    critic_observation_space,
    group_observation_key_spaces,
)
from beyond_all_reason_reinforcement_learning.victory_callback import VictoryCallback

environment_configuration = ReinforcementLearningEnvironmentConfiguration(
    # The time limit drawn for each game (the user's choice, 2026-12-24), so that the length of the game, in the
    # observation, means something; long, so that nearly every game has a winner (the user's choice; 6 to 12 minutes in
    # version_2: against itself, 40 % of the games were over before 12 minutes, 67 % before 20). The evaluations keep
    # the scenario's 8 minutes
    # (play_games.py --scenario combined_arms_commander_factories).
    game=GameConfiguration(
        # The starting armies are drawn apart from the league: half of its games have them too.
        scenario=replace(
            combined_arms_commander_factories,
            maximum_game_minutes=(20.0, 30.0),
            starting_armies=StartingArmies(share_of_games=0.5, maximum_units=50),
        ),
        controllers=[Agent(), Agent()],
    ),
    # At most 50 allies and 50 enemies, the nearest (the user's choice, 2026-12-22), so that the observation stays small:
    # a side can have 100 units at once, but had more than 50 in 0.7 % of the steps, and 13 at most in half of them
    # (200 games of checkpoint_000171 against AttackNearest, 100 units per side in a whole game then); the counts give
    # their true number. The factories, 2 per side, are in the building lists, sized by the game.
    observation=ObservationConfiguration(
        maximum_weapons_per_unit=1,
        version=4,
        maximum_ally_units=50,
        maximum_enemy_units=50,
        maximum_units_per_enemy_allyteam=50,
    ),
    # A decision every 3.2 seconds (32 frames, ~1 second, until version_4): 3 times more of the game in as many decisions;
    # in between, the units go on with their order, the engine aims and shoots.
    action=ActionConfiguration(decision_interval_frames=96),
    rewards=RewardWeights(damage_dealt=0.0, damage_received=0.0, kill=0.0, victory=1.0, defeat=-1.0),
    # A draw is worth 0. Cut at its time limit instead, the game went on with the value the critic expected: with 5 times
    # the enemy's units, not finishing was worth almost a victory (version_1, 63 % of draws).
    time_limit_ends_game=True,
)

factories = ExperimentationConfiguration(
    experimentation_name="factories",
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
configuration = factories.reinforcement_learning_configuration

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
    # The critic is apart, one for both policies.
    "centralized_critic": False,
}
configuration.group_critic_architecture = BeyondAllReasonCritic
configuration.group_critic_architecture_configuration = {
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
    "activation_function_class": nn.ReLU,
}
# The critic's observation, apart from the units' (critic_observation_once_per_alliance).
configuration.group_critic_observation_space = critic_observation_space(environment_configuration)

# ── Ray: an object store of 16 GB (/dev/shm, 95 GB here); capped, as Ray's default (30 % of the RAM) let it grow ──
factories.ray_object_store_memory = 16 * 1024**3
# Ray's memory monitor kills a worker beyond 91 % of the machine's memory (the desktop included; Ray's default 95 %
# let the machine saturate): RLlib restarts a killed environment runner (its engines die with it), Tune resumes a
# killed trial from its last checkpoint (maximum_trial_failures). The engines leak ~0.25 GB/h.
factories.ray_memory_usage_threshold = 0.91

# ── Multi-agent: up to 100 units alive at once per side, each one an agent born with it ──
# The commander has its policy, every other unit shares the other (policies.py).
configuration.is_multi_agents = True
configuration.policies = ROLE_POLICIES
configuration.policy_mapping_function = policy_mapping(combined_arms_commander_factories)

# One unit in 5 learns, drawn at its birth, and the commander always (it carries the critic's observation, alive during
# the whole game): the units of a team live the same moments with the same advantage, a batch holds more games instead.
configuration.learning_agent_share = 0.2

# ── League: half self-play, half against the policy's earlier checkpoints (version_N/league/) ──
configuration.league = LeagueConfiguration(
    self_play_share=0.5,
    checkpoint_frequency=20,  # an update lasts ~5 times longer since version_5 (100 before)
    number_checkpoints_to_keep=20,
)

# ── Start: version_6 at its last update (182): its two policies and its critic ──
# Relative to this repository root, where the training scripts run; train.py's --initialization_checkpoint_path
# replaces it.
configuration.initialization_checkpoint_path = Path(
    "experiments/marrvin/factories/base/version_6/training/"
    "GroupCriticPPO_beyond_all_reason_reinforcement_learning.ray_multi_agent_environment."
    "RayMultiAgentEnvironment_c69da_00000_0_2026-12-27_11-25-02/"
    "checkpoint_000090"
)

# The critic alone learns first (the user's idea, 2026-12-24): the start's critic does not know the
# starting armies.
configuration.number_critic_only_iterations = 4

# ── Environment ───────────────────────────────────────────────────────────────
configuration.disable_environment_checking = True
configuration.normalize_actions = False
configuration.flatten_observations = False
configuration.compress_observations = False

# ── PPO hyperparameters ───────────────────────────────────────────────────────
configuration.training_name = "base"
# 0.995 until version_2: a victory 20 minutes later (1125 decisions) was worth 0.4 % of itself, 10 % with 0.998, 47 % with
# a decision every 3.2 seconds (version_5). 0.996 since version_6, to win sooner (the user's choice, 2026-12-27: units slept
# in a corner instead of finishing a won game): 22 % for a victory 20 minutes later, 68 % for 5 minutes.
configuration.gamma = 0.996
configuration.lambda_gae = 0.95
configuration.learning_rate = 3e-4
configuration.gradient_clip = 0.5
configuration.clip_policy_parameter = 0.2
# 0.005 let the entropy drift up in five_versus_one_to_five_attack_nearest_ppo (4.8 -> 6.7 over 3 hours).
configuration.entropy_coefficient = 0.001
configuration.value_function_loss_coefficient = 1.0
configuration.number_epochs = 3
# The critic per alliance: the advantages and the value loss once per alliance and time step.
configuration.group_critic = True
# The keys the environment leaves to the critic's observation of the alliance (terrain_once_per_alliance).
configuration.group_observation_key_spaces = group_observation_key_spaces(environment_configuration)
# Cut episodes: a dead unit ends at once (terminate_dead_agents) with its alliance's advantage, and a cut game is
# bootstrapped with its alliance's value. Batches of 196608 agent steps, 4 times the large arena's, used 3 times instead
# of 10: more games per update for about as many gradient steps (288 against 240). Measured (2026-12-22): ~52 games per
# update, 3.5 to 4 minutes, 16 GB of the GPU, 14 of the 16 GB of Ray's object store.
configuration.count_steps_by = "agent_steps"
configuration.batch_mode = "truncate_episodes"
configuration.rollout_fragment_length = "auto"
configuration.train_batch_size = 196608
configuration.minibatch_size = 2048
configuration.sample_timeout_s = 600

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
# Against the policy the training started from (the user's idea, 2026-12-29): the progress of the self-play. 200 games,
# a reward within ± 0.13; on the training's 18 engines, ~20 minutes (estimated: play_games.py played 12 games per
# minute on 18 engines), every 20 updates, which last ~5 hours.
configuration.evaluation_function = play_against_initial_policy
configuration.evaluation_interval = 20
configuration.evaluation_duration = 200
# On the normal start, whatever the training draws: comparable from a version to the next.
configuration.evaluation_reset_options = {"starting_armies": False}

# ── No stopping criterion: stopped by hand ───────────────────────────────────
# VictoryCallback still reports the rates (seen from one side) and the draws.
configuration.callback = VictoryCallback
configuration.stopping_criterion = None

# ── Checkpoints: the 10 latest (11-13 MB each) ───────────────────────────────
# Every 2 iterations (10 until version_4, whose updates were shorter): a checkpoint with its ONNX export takes ~15 s.
configuration.checkpoint_frequency = 2
# Tune resumes the trial from its last checkpoint after a failure (a worker killed for the memory, an engine lost),
# up to 5 times over the whole training: version_0 diverged, and its 100 restarts from the same broken checkpoint each
# diverged again (training.log 11 GB, 2026-12-07).
configuration.maximum_trial_failures = 5
# Each checkpoint with its policy exported to ONNX, playable whatever the code becomes (Checkpoint).
configuration.export_policies_at_checkpoint = True
configuration.number_checkpoint_to_keep = 10
configuration.checkpoint_score_attribute = None
# display_episodes.py shows the latest checkpoint (it needs a metric to choose one).
factories.display_episodes_configuration.checkpoint_score_attribute = (
    "training_iteration"
)
factories.display_episodes_configuration.checkpoint_score_order = "max"
