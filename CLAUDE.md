# Beyond_All_Reason_Reinforcement_Learning

Agents trained on Beyond All Reason: the bridge between the environment and the user's reinforcement learning library.
Created on 2026-10-22 from code that was in Maxalaar_Reinforcement_Learning and in the environment repository.

## Conventions
- Discuss with the user in French. Names in full, no acronyms in file, folder and identifier names.
- Conda environment `Beyond_All_Reason_Reinforcement_Learning`, where trainings run: this package, the environment and
  the library installed with `pip install -e` (see documentation/installation.md). On NixOS only, the conda variable
  `TORCH_DISABLE_NATIVE_JIT=1` (see the library's CLAUDE.md). The library's own environment has no Beyond All Reason
  package (the user's rule: it knows no game).
- Scripts run from this repository root (experiments/ is relative to the working directory); trainings use the
  scripts of Maxalaar_Reinforcement_Learning (`python ../Maxalaar_Reinforcement_Learning/scripts/...`).
- Configuration files define a variable named like the file. Short names (decided with the user, 2026-12-21): the
  scenario's line and what differs (rear_spawn_self_play, large_arena_self_play), PPO and marrvin by default (a suffix
  otherwise: _appo, _ppo for the 31 GB machine); renamed with their folders in experiments/ on every machine.

## Repositories (decided with the user, 2026-10-22)
- Three repositories side by side in the same parent folder (../), one direction of dependency:
  - Beyond_All_Reason_Environment: the game only (scenarios, environment, engine); no reinforcement learning library;
  - Maxalaar_Reinforcement_Learning: the generic library; knows no game;
  - this one: depends on both. Game code goes to the environment, generic code to the library, the rest here.
- The environment is named by class path (`environment_name` =
  "beyond_all_reason_reinforcement_learning.ray_multi_agent_environment.RayMultiAgentEnvironment"), registered by the
  library (register_environments.register_environment).

## Who plays a team (decided with the user, 2026-11-06)
- Agent() is the bridge to RLlib (trainings); Checkpoint(path) is played by RayMultiAgentEnvironment, hidden from RLlib
  (checkpoint_controller.py); the scripted controllers run in the gadget. scripts/play_games.py plays checkpoints and
  scripted teams without RLlib's Algorithm; its environment configuration always comes from the configuration file.
- It replaced evaluate_against_controller.py and evaluate_checkpoints_against_each_other.py without a direct comparison
  of the same checkpoint (stopped by the user's choice as too long): version_1 at iteration 984 won 82 of 109 games
  against AttackNearest. Training against a Checkpoint: wrapper checked with the engine, no real training run yet.

## Documentation (merged 2026-11-29)
- documentation/project_map.md: where everything is, in the three repositories and in an experiment's folder;
  documentation/experiments.md: every training and evaluation, with its results (add each new one there);
  documentation/architecture.pdf (typst compile documentation/architecture.typ): the network since 2026-11-28, then
  the one before. Keep them up to date rather than adding experiment history here.
- `./run.sh <script>` runs python in the conda environment, activated or not.
- Monitoring (decided with the user, 2026-12-10): `python ../Maxalaar_Reinforcement_Learning/scripts/monitoring.py`
  from this folder shows every training of experiments/ in TensorBoard here (light theme), and this machine's
  resources (section 4_machine, every 5 s, since 2026-12-15);
  `python ../Maxalaar_Reinforcement_Learning/scripts/synchronize.py` does, every 10 minutes, Hugging Face (below) then
  the private Weights & Biases project maxalaar/Beyond_All_Reason_Reinforcement_Learning (each machine sends its own
  trainings; wandb login done on marrvin, where it runs detached, log in
  ~/.cache/maxalaar_reinforcement_learning/synchronization/Beyond_All_Reason_Reinforcement_Learning.log). The same
  curves on both, sections ranked 1_learning, 2_environment (episode and victories), 3_performance; this project's in
  monitoring/curves.py. Trackio was dropped (its page lagged at each action), MLflow twice (too many options, its view
  cannot be fixed by a link); a Hugging Face Space for TensorBoard needs a PRO subscription. The W&B account was moved
  to the Free plan by the user (its Pro trial had expired).
- Two machines (2026-12-04): experiments/ shared through a private Hugging Face dataset
  (<account>/Beyond_All_Reason_Reinforcement_Learning_experiments), by the library's scripts/synchronize.py: curves, parameters, exported policies, evaluations, not the rest of the checkpoints.
  Hugging Face and Weights & Biases are a copy of each machine (decided with the user, 2026-12-15): what is deleted
  here (Tune's purged checkpoints, a training version) is deleted there, a machine's own files win over what is online;
  before, Hugging Face kept the policies of every purged checkpoint. A policy to keep must be kept on the machine. experiments/<machine>/<configuration>/... (decided with the user, 2026-12-04): the machine is its host name in
  lower case (marrvin: the 40-thread machine; ultralisk: the user's own), the library adds it; Hugging Face has the
  same layout, each machine sends its own folder and receives the others'. Not via GitHub.

## Decisions that shape the code
- No unit type one-hot in the observation (user's choice, 2026-10-23): a unit is known by its chassis and weapons,
  every unit uses the same policy, the observation has the same size in every scenario.
- The target point is one Beta per coordinate scaled to the map (BeyondAllReasonModule, _BetaTarget, since
  2026-12-09; α, β = 1 + softplus, at most 1000: no parameter goes to infinity). The Gaussian squashed by tanh before
  it (2026-10-25) was removed without compatibility: the checkpoints exported with it are no longer played correctly.
- The commander keeps "fight" (the user's choice): under it, a builder attacks enemies within ~450 elmos first, and
  repairs or reclaims only when none is near (CBuilderCAI::ExecuteFight). units.armada.commander is armcom; the old
  units...t1.commander was the decoy (armdecom), now decoy_commander. The user does not see the attack orders' aim as a
  problem: "fight" (attack-move) does the offensive moves.
- Team outcome (2026-11-05): a whole team wins (+1) or loses (-1) together, its dead units too. Without
  terminate_dead_agents, a dead unit has no observation but is not done (RLlib completes its waiting action at the
  end); MultiAgentEpisode.cut() drops waiting actions, so batch_mode must then be "complete_episodes" (a test checks it).
- Exported policies and versioned observations (2026-11-08): each checkpoint carries policies/<policy>/policy.onnx +
  policy.json (export_policies_at_checkpoint in every configuration), so a policy plays without its class and the
  architecture changes in place. The observation is versioned instead (ObservationConfiguration.version 1, 2, 3; frozen
  by tests of the environment) and chosen per team (Agent(observation=...)); a checkpoint without exported policy is
  refused by Checkpoint.
- The ONNX ends at the action (decided with the user, 2026-12-09): observation -> deterministic action (the command's
  argmax, the target's mean), the distribution inside it, no exploration; Checkpoint plays it as it is (no
  `deterministic` option anymore), so a distribution changed later breaks no exported policy. The 70 policies exported
  before were converted once on marrvin (their policy.json says "converted") and sent to Hugging Face.
- Observation version 3 and the alliance architecture (2026-11-28): keys actor_* and critic_* (context, command_mask,
  terrain shared), each enemy alliance in its own lists (maximum_enemy_alliances slots), is_vital, the counts of every
  list taken before truncation, the critic seen from no unit. The module reads version 3 only: the configurations in
  version 1 or 2 are in legacy/configurations (not versioned since 2026-11-29, with their results in
  legacy/experiments); configurations/ holds only the ones in use (the rear-spawn self-play: PPO, and since 2026-12-03
  PPO and APPO for the 40-thread machine).
- Observation version 4 (2026-12-24, factories): version 3 and the length of the game at the end of the context, the scale
  of the time fraction. BeyondAllReasonModule.set_state widens the context's first layer with weights of 0, so a training
  starts from a checkpoint of version 3. A draw is worth 0 with the environment's time_limit_ends_game=True; without it,
  the time limit cuts the game and the learning goes on with the critic's value. The user refuses that a draw count as a
  defeat (2026-12-23).
- A policy for the commander, one critic (decided with the user, 2026-12-27; factories version_6): commander_policy and
  unit_policy (policies.py, by the agent's name; the placed units of a scenario take the first numbers), the same
  architecture, model_config["centralized_critic"] = False, and one BeyondAllReasonCritic for the team
  (configuration.group_critic_architecture, the library's group_critic/critic_module.py), so the same advantage for the
  commander and the units. The three are saved, resumed and put in the league together; a checkpoint of one policy starts
  all three (copies) and still plays every unit in play_games.py. RayMultiAgentEnvironment.possible_agents holds one
  unit to be built per team with factories (RLlib reads each policy's spaces from the possible agents).
- Starting armies (decided with the user, 2026-12-29; factories version_7): half of the training's games start with 0 to
  50 units more per side (the environment's StartingArmies), drawn apart from the league, to learn to finish a won game.
  The evaluations leave them out (evaluation_reset_options; play_games.py without --starting_armies): results compare
  from a version to the next.
- APPO (2026-12-03): BeyondAllReasonModule has a target network (_target_actor, a copy of the actor made by the learner
  only, out of the weights sent to the env runners; the parameters keep their names). The critic per alliance is one
  pipeline for PPO and APPO (decided with the user, 2026-12-03): the same environment options, critic table
  (GroupCriticTable, in GroupCriticPPO / GroupCriticAPPO's learner pipeline), keys once per alliance and advantage
  standardization (group_critic_standardize_advantages); only GAE (PPO) and V-trace (APPO) differ. APPO version_0,
  before it (critic on the units' observations, no standardization), sent both commanders to one corner of the map
  whatever their side: team 0 won 95 %.
- Critic per alliance (2026-11-28): Maxalaar_Reinforcement_Learning's group_critic (configuration.group_critic = True)
  computes the critic and GAE once per alliance and time step from the infos critic_group and critic_time;
  env_config["terminate_dead_agents"] ends a unit at its death (allows "truncate_episodes");
  env_config["critic_observation_once_per_alliance"] puts the critic's keys in one living unit's infos per alliance
  (the module given model_config["critic_observation_space"]). It saves ~7 % only: the terrain is 64 kB of a unit's
  85 kB.
- Terrain once per alliance (2026-11-29): env_config["terrain_once_per_alliance"] (needs
  critic_observation_once_per_alliance) takes the terrain out of the agents' observations; the critic's observation
  of the alliance carries it. The library puts it back for the policy (configuration.group_observation_key_spaces =
  group_observation_key_spaces(configuration): AddGroupObservationKeys in the env-to-module pipeline, the learner
  from its critic table). The module and the exported ONNX still see the terrain: checkpoints of either kind play.
  Measured 12 iterations in: driver 0.8, algorithm 1.4, learner 3.1, env runners 2.3 GB, against 1.2, 2.9, 4.7, 4.9
  without it (~6 GB less).

## Running trainings
- Never start a real training before the user says so; once started, check it every 3 hours (state, restarts,
  metrics, RAM, checkpoint), a short report in French.
- Memory (31 GB, no swap): a training takes ~19-24 GB, the desktop 7-10 GB; a game window beside a training is enough
  to saturate it (2026-11-29). Unexplained: +0.25 GB/h outside the engines (2026-11-29).
- Restarts, without a supervisor (decided with the user, 2026-12-04; start_training.sh removed): only the library's two
  scripts are launched. The configuration sets Ray's own options: ray_memory_usage_threshold (0.91: Ray's memory
  monitor kills a worker), maximum_trial_failures (Tune's max_failures: resumes the trial from its last checkpoint,
  fixed when a training starts); RLlib restarts a dead environment runner only since the
  library's patches/env_runner_restart.py (2026-12-26; before, Ray had deleted its environment creator, 425 kB with a
  league: 3 runners of factories version_5 lost for good, killed while 8 engines of play_games.py played beside the
  training; 3 engines at most beside it on marrvin); the engines die with their
  environment runner (setpriv --pdeathsig). Not yet seen in a real training. The failures are in the trial's
  error.txt, the memory in result.json (perf/ram_util_percent, the monitoring's performance/memory_used_percent).
- Everything of a training is in its folder version_N (decided with the user, 2026-12-04): RLlib's trial and
  evaluations/ (play_games.py runs on its checkpoints, redirected there by hand, until the library evaluates by
  itself). One family of checkpoints, the trial's, its 10 latest (number_checkpoint_to_keep = 10, the user's
  choice): no saved_checkpoints/, the older ones of every version deleted (among them version_1's iteration 984 and
  version_4's iteration 1506, the references of experiments.md). Keeping the best model will be the library's
  evaluation of each new policy against the best former one, not done yet. The logs of
  start_training.sh are deleted (what mattered is in experiments.md). No curriculum in this repository anymore (the
  library keeps it).
