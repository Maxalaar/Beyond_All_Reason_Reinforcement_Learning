# Beyond All Reason reinforcement learning

Installation: [documentation/installation.md](documentation/installation.md). Where everything is:
[documentation/project_map.md](documentation/project_map.md).

## Train

```bash
python ../Maxalaar_Reinforcement_Learning/scripts/train.py --experimentation_configuration_file <configuration>

python ../Maxalaar_Reinforcement_Learning/scripts/train.py --experimentation_configuration_file configurations/rear_spawn_self_play_ppo.py
```

## Watch policies play

```bash
python scripts/play_games.py --experimentation_configuration_file <configuration> --teams <team> <team> --game_speed <speed>

python scripts/play_games.py --experimentation_configuration_file configurations/rear_spawn_self_play.py --teams experiments/marrvin/rear_spawn_self_play/reinforcement_learning/base/version_1 AttackNearest --game_speed 2 --episodes 2
```

A team is one of:
- a training, its latest checkpoint: `experiments/marrvin/rear_spawn_self_play/reinforcement_learning/base/version_1`
  (since 2026-12-21, a new training is in `experiments/<machine>/<configuration>/base/version_N`)
- a checkpoint: `experiments/marrvin/rear_spawn_self_play/reinforcement_learning/base/version_1/GroupCriticPPO_beyond_all_reason_reinforcement_learning.ray_multi_agent_environment.RayMultiAgentEnvironment_23c13_00000_0_2026-12-09_19-34-16/checkpoint_000682`
- a scripted controller, with its options: `AttackNearest`, `'AttackNearest(move_commander=False)'` (the commander stays
  where it starts; by default it attacks too)

## Monitor

Here, TensorBoard on http://127.0.0.1:6006/?darkMode=false#timeseries:

```bash
python ../Maxalaar_Reinforcement_Learning/scripts/monitoring.py --refresh_seconds <seconds>

python ../Maxalaar_Reinforcement_Learning/scripts/monitoring.py --refresh_seconds 60
```

Online, Weights & Biases on https://wandb.ai/maxalaar/Beyond_All_Reason_Reinforcement_Learning (and the experiments
shared with the other machines through Hugging Face):

```bash
python ../Maxalaar_Reinforcement_Learning/scripts/synchronize.py --period_seconds <seconds>

python ../Maxalaar_Reinforcement_Learning/scripts/synchronize.py --period_seconds 600
```
