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
- `configurations/`: the experiments (`environment_name` is the class path of `RayMultiAgentEnvironment`):
  - `one_versus_one_ppo.py`: 1 agent against 1 passive Pawn;
  - `five_versus_five_passive_ppo.py`: 5 agents against 5 passive Pawns;
  - `five_versus_one_to_five_attack_nearest_ppo.py`: 5 agents against 1 to 5 Pawns (drawn each episode) that attack
    the nearest enemy;
  - `five_versus_five_attack_nearest_ppo.py`: 5 agents against 5 Pawns that attack the nearest enemy;
  - `combined_arms_attack_nearest_ppo.py`: 3 Shellshockers, 5 Stouts and 10 Pawns against 3 to 6 Stouts and 15 to 30
    Pawns that attack the nearest enemy;
  - `pawn_curriculum.py`: 1v1 and 5v5 against passive Pawns, then combined arms, numbered from 1, each until its
    victory rate (90 %, 90 %, 80 %), every stage starting from the weights of the previous;
  - `five_versus_five_hold_and_fire_ppo.py`: 5 agents against 5 still Pawns that shoot back (not in the curriculum:
    the agents learned to avoid the fight);
  - `combined_arms_self_play_ppo.py`: combined arms in self-play;
  - `combined_arms_commander_self_play_ppo.py`: a commander and combined arms per side in self-play, the game ends
    when a commander dies;
  - `combined_arms_commander_rear_spawn_self_play_ppo.py`: the same, spawned at the rear of each half (the current
    line, the only one in observation version 3).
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
# The curriculum (1v1, 5v5, combined arms): the same command resumes it where it stopped
python ../Maxalaar_Reinforcement_Learning/scripts/curriculum_training.py \
    --curriculum_configuration_file configurations/pawn_curriculum.py

# One experiment
python ../Maxalaar_Reinforcement_Learning/scripts/reinforcement_learning_training.py \
    --experimentation_configuration_file configurations/one_versus_one_ppo.py

# Watch a trained policy in the game window, here at 4 times real time (Alt+= and Alt+- change it in the window)
python ../Maxalaar_Reinforcement_Learning/scripts/display_episodes.py \
    --experimentation_configuration_file configurations/combined_arms_self_play_ppo.py \
    --reinforcement_learning_path experiments/combined_arms_self_play_ppo/reinforcement_learning/base/version_2 \
    --environment_configuration '{"game_speed": 4}'

# Games between teams: each one a checkpoint, a training (its latest checkpoint) or a scripted controller
python scripts/play_games.py \
    --experimentation_configuration_file configurations/combined_arms_commander_rear_spawn_self_play_ppo.py \
    --teams experiments/combined_arms_commander_rear_spawn_self_play_ppo/reinforcement_learning/base/version_1 AttackNearest

# The curves on one page in the browser (Trackio): every training brought up to date, the experimentation trained last
# shown (or the one named), all its versions on each curve; Ctrl+C stops it. Any python: it moves to its own conda
# environment. The Beyond All Reason section: configurations/monitoring_curves.py
python ../Maxalaar_Reinforcement_Learning/scripts/monitoring.py

pytest                                              # tests, without the engine
```
