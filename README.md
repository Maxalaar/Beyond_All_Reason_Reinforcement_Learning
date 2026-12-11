# Beyond All Reason reinforcement learning

Agents trained on the real-time strategy game [Beyond All Reason](https://www.beyondallreason.info/), with
[Maxalaar_Reinforcement_Learning](https://github.com/Maxalaar/Maxalaar_Reinforcement_Learning) (a layer over Ray RLlib)
and the environment of [Beyond_All_Reason_Environment](https://github.com/Maxalaar/Beyond_All_Reason_Environment).

| Repository | Role |
|---|---|
| Beyond_All_Reason_Environment | the game as an environment, without any reinforcement learning library |
| Maxalaar_Reinforcement_Learning | generic training, evaluation and export; knows no game |
| **this one** | what joins them: RLlib adapter, network, victory metric, experiments |

## Contents

Where everything is: [documentation/project_map.md](documentation/project_map.md). Every training and its results:
[documentation/experiments.md](documentation/experiments.md). The network: [documentation/architecture.pdf](documentation/architecture.pdf).

- `src/beyond_all_reason_reinforcement_learning/`
  - `ray_multi_agent_environment.py`: `RayMultiAgentEnvironment`, the RLlib `MultiAgentEnv` of the game (one agent per
    unit; teams played by a checkpoint; a critic per alliance; a `render_mode` opens the game window);
  - `architecture/`: `BeyondAllReasonModule`, attention over the entities (each unit and its weapons, then each
    alliance, then the whole situation), and its centralized critic, called once per alliance;
  - `checkpoint_controller.py`: `Checkpoint(path)`, a team played by an exported policy (ONNX);
  - `victory_callback.py`: `VictoryCallback`, victory and defeat rates over the last 100 episodes of each env runner,
    and the victory rate against each number of opponents.
- `configurations/`: the experiments in use, `combined_arms_commander_rear_spawn_self_play_ppo.py` (a commander and
  combined arms per side, spawned at the rear of each half, in self-play; the game ends when a commander dies;
  observation version 3), and the same game on a larger machine (40 threads, 188 GB, a 24 GB GPU):
  `..._ppo_large_machine.py` (PPO) and `..._appo.py` (APPO with the critic per alliance). `environment_name` is the class path of `RayMultiAgentEnvironment`.
- `monitoring/curves.py`: the Beyond All Reason curves of the monitoring page.
- `scripts/play_games.py`: games between checkpoints, trainings and scripted controllers, without RLlib.
- `run.sh`: runs a script in the conda environment, activated or not.
- `documentation/`: the project map, the experiments, the architecture.
- `experiments/<machine>/`: the results of the experiments in use, one folder per machine (its host name in lower
  case: marrvin, ultralisk), not versioned, shared through Hugging Face: each training's folder `version_N` holds its
  checkpoints, logs and evaluations.
- `legacy/`: what is not used anymore, not versioned: `legacy/configurations` (the Pawn curriculum and its stages,
  1 against 1, 5 against 5, combined arms against AttackNearest, the first self-plays, in observation versions 1 and 2)
  and `legacy/experiments` (their results). See [documentation/experiments.md](documentation/experiments.md).

## Installation

The three repositories side by side, in this project's conda environment (Python 3.13):

```bash
conda create -n Beyond_All_Reason_Reinforcement_Learning python=3.13
conda activate Beyond_All_Reason_Reinforcement_Learning
git clone https://github.com/Maxalaar/Beyond_All_Reason_Environment.git
git clone https://github.com/Maxalaar/Maxalaar_Reinforcement_Learning.git
git clone https://github.com/Maxalaar/Beyond_All_Reason_Reinforcement_Learning.git
pip install -e Beyond_All_Reason_Environment -e Maxalaar_Reinforcement_Learning -e Beyond_All_Reason_Reinforcement_Learning
python Beyond_All_Reason_Environment/scripts/download_game_data.py    # engine, game and maps
# For the editor (VSCodium, VS Code: .vscode/settings.json): .venv, a link to the conda environment
ln -sfn "$CONDA_PREFIX" Beyond_All_Reason_Reinforcement_Learning/.venv
```

## Usage

From this repository root, with the scripts of Maxalaar_Reinforcement_Learning. `./run.sh` in place of `python` runs
them in the conda environment without activating it (`./run.sh scripts/play_games.py ...`).

```bash
# Train the current experiment: a new version_N (Ray kills a worker beyond ray_memory_usage_threshold, Tune resumes
# the trial from its last checkpoint: maximum_trial_failures, both in the configuration)
python ../Maxalaar_Reinforcement_Learning/scripts/reinforcement_learning_training.py \
    --experimentation_configuration_file configurations/combined_arms_commander_rear_spawn_self_play_ppo.py

# Resume a version
python ../Maxalaar_Reinforcement_Learning/scripts/continue_reinforcement_learning_training.py \
    --experimentation_configuration_file configurations/combined_arms_commander_rear_spawn_self_play_ppo.py \
    --reinforcement_learning_path experiments/<machine>/combined_arms_commander_rear_spawn_self_play_ppo/reinforcement_learning/base/version_N

# Games between teams: each one a checkpoint, a training (its latest checkpoint) or a scripted controller;
# --game_speed 2 shows them in the game window, --swap_sides plays half of them on each side
python scripts/play_games.py \
    --experimentation_configuration_file configurations/combined_arms_commander_rear_spawn_self_play_ppo.py \
    --teams experiments/<machine>/combined_arms_commander_rear_spawn_self_play_ppo/reinforcement_learning/base/version_4 AttackNearest

# Every training of experiments/ on one page: TensorBoard here (light theme), read again every minute; Ctrl+C stops
# it. Once: pip install -e "../Maxalaar_Reinforcement_Learning[monitoring]". The Beyond All Reason curves of the page:
# monitoring/curves.py
python ../Maxalaar_Reinforcement_Learning/scripts/monitoring.py

# Every 10 minutes (--once: one time), until Ctrl+C:
# - the results shared between machines (curves, parameters, exported policies, evaluations; not the rest of the
#   checkpoints) through a private Hugging Face dataset, <account>/Beyond_All_Reason_Reinforcement_Learning_experiments:
#   sends what changed here, receives what changed elsewhere. The layout of experiments/, one folder per machine;
# - the curves of this machine's trainings sent to the private Weights & Biases project
#   <account>/Beyond_All_Reason_Reinforcement_Learning, the same as the page here.
# Once: pip install -e "../Maxalaar_Reinforcement_Learning[synchronization]", hf auth login and wandb login.
python ../Maxalaar_Reinforcement_Learning/scripts/synchronize.py

pytest                                              # tests, without the engine
```
