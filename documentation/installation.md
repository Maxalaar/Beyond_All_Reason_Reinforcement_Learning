# Installation

The three repositories side by side, in this project's conda environment (Python 3.13):

```bash
conda create -n Beyond_All_Reason_Reinforcement_Learning python=3.13
conda activate Beyond_All_Reason_Reinforcement_Learning
git clone https://github.com/Maxalaar/Beyond_All_Reason_Environment.git
git clone https://github.com/Maxalaar/Maxalaar_Reinforcement_Learning.git
git clone https://github.com/Maxalaar/Beyond_All_Reason_Reinforcement_Learning.git
pip install -e Beyond_All_Reason_Environment -e "Maxalaar_Reinforcement_Learning[monitoring,synchronization]" -e Beyond_All_Reason_Reinforcement_Learning
python Beyond_All_Reason_Environment/scripts/download_game_data.py    # engine, game and maps
# For the editor (VSCodium, VS Code: .vscode/settings.json): .venv, a link to the conda environment
ln -sfn "$CONDA_PREFIX" Beyond_All_Reason_Reinforcement_Learning/.venv
```

Synchronization between machines (`scripts/synchronize.py` of the library): `hf auth login` (a token with write
access) and `wandb login`, once per machine.

Scripts run from the root of this repository; `./run.sh` in place of `python` runs them in the conda environment
without activating it. Tests, without the engine: `pytest`.
