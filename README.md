# Beyond All Reason reinforcement learning

Agents trained on the real-time strategy game [Beyond All Reason](https://www.beyondallreason.info/), with
[Maxalaar_Reinforcement_Learning](https://github.com/Maxalaar/Maxalaar_Reinforcement_Learning) (a layer over Ray RLlib)
and the environment of [Beyond_All_Reason_Environment](https://github.com/Maxalaar/Beyond_All_Reason_Environment).

| Repository | Role |
|---|---|
| Beyond_All_Reason_Environment | the game as an environment, without any reinforcement learning library |
| Maxalaar_Reinforcement_Learning | generic training, curriculum, evaluation and export; knows no game |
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
- `configurations/`: the experiments in use (`environment_name` is the class path of `RayMultiAgentEnvironment`):
  - `combined_arms_commander_rear_spawn_self_play_ppo.py`: a commander and combined arms per side, spawned at the rear
    of each half, in self-play; the game ends when a commander dies (the current line, observation version 3);
  - `one_versus_one_ppo.py`: 1 agent against 1 passive Pawn (observation version 1: to move to version 3 to train);
  - `monitoring_curves.py`: the Beyond All Reason curves of the monitoring page;
  - `legacy/`: the configurations not used anymore, kept to read their experiments (see
    [documentation/experiments.md](documentation/experiments.md)): the Pawn curriculum and its stages, the 5 against 5,
    combined arms against AttackNearest, the first self-plays (observation versions 1 and 2: they load, but the
    network reads version 3 only).
- `scripts/play_games.py`: games between checkpoints, trainings and scripted controllers, without RLlib.
- `run.sh`: runs a script in the conda environment, activated or not.
- `documentation/`: the project map, the experiments, the architecture.
- `experiments/`: the results (checkpoints, logs, evaluations), not versioned.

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
```

## Usage

From this repository root, with the scripts of Maxalaar_Reinforcement_Learning. `./run.sh` in place of `python` runs
them in the conda environment without activating it (`./run.sh scripts/play_games.py ...`).

```bash
# Train the current experiment, kept alive by its supervisor (restarts it from its checkpoint after a memory stop);
# TRAINING_PATH=experiments/.../version_N resumes that version instead of starting a new one
bash experiments/combined_arms_commander_rear_spawn_self_play_ppo/start_training.sh

# One training without the supervisor
python ../Maxalaar_Reinforcement_Learning/scripts/reinforcement_learning_training.py \
    --experimentation_configuration_file configurations/combined_arms_commander_rear_spawn_self_play_ppo.py

# Games between teams: each one a checkpoint, a training (its latest checkpoint) or a scripted controller;
# --game_speed 2 shows them in the game window, --swap_sides plays half of them on each side
python scripts/play_games.py \
    --experimentation_configuration_file configurations/combined_arms_commander_rear_spawn_self_play_ppo.py \
    --teams experiments/combined_arms_commander_rear_spawn_self_play_ppo/reinforcement_learning/base/version_4 AttackNearest

# The curves on one page in the browser (Trackio): every training of experiments/ brought up to date, each
# experimentation a project to pick at the top of the page, all its versions on each curve; Ctrl+C stops it. Any
# python: it moves to its own conda environment. The Beyond All Reason section: configurations/monitoring_curves.py
python ../Maxalaar_Reinforcement_Learning/scripts/monitoring.py

pytest                                              # tests, without the engine
```
