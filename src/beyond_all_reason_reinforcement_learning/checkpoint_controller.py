"""A team played by the policy of a checkpoint, without RLlib's Algorithm and without the policy's code.

For the environment, Checkpoint is an Agent: the units of its team are agents, decided from Python. CheckpointPlayers
decides for them: RayMultiAgentEnvironment hides them from RLlib, as if they were a scripted team, and
scripts/play_games.py plays whole games with them alone.

A checkpoint plays its exported policy (<checkpoint>/policies/<policy>/policy.onnx, written by
Maxalaar_Reinforcement_Learning's export/policy_export.py, during the training or by its scripts/export_policies.py),
with the observation its policy.json says it was trained on: the policy plays whatever the architecture and the
observation of the environment became since. The ONNX gives the action itself, the most likely one (no exploration):
the action distribution is inside it, so the code here needs none.

A checkpoint of several policies (policies.py: the commander's and the units') gives each unit its own; the only policy
of an older checkpoint plays every unit.
"""

import ast
import dataclasses
import json
import re
from dataclasses import dataclass
from pathlib import Path

import beyond_all_reason_environment.controllers as controllers
import numpy as np
from beyond_all_reason_environment.controllers import Agent, Controller
from beyond_all_reason_environment.reinforcement_learning_environment_configuration import ObservationConfiguration
from ray.rllib.utils.serialization import gym_space_from_dict

from beyond_all_reason_reinforcement_learning.policies import (
    COMMANDER_POLICY,
    ROLE_POLICIES,
    UNIT_POLICY,
    commander_agents,
)

# What marks a folder as a checkpoint, and where it keeps its exported policies (policy_export.py). A checkpoint
# received from another machine (scripts/synchronize.py of Maxalaar_Reinforcement_Learning) holds its
# exported policies only, without RLlib's files: it is a checkpoint too.
CHECKPOINT_FILE = "rllib_checkpoint.json"
POLICIES = "policies"
DESCRIPTION_FILE = "policy.json"


def policy_directories(checkpoint_path: Path) -> dict[str, Path]:
    """The folder of each exported policy of a checkpoint, by name: its only one, or one per role (policies.py)."""
    directories = {path.parent.name: path.parent for path in (checkpoint_path / POLICIES).glob(f"*/{DESCRIPTION_FILE}")}
    if len(directories) != 1 and set(directories) != ROLE_POLICIES:
        raise ValueError(
            f"{checkpoint_path}: exported policies {sorted(directories)}, one expected, or {sorted(ROLE_POLICIES)}; "
            "export it with python ../Maxalaar_Reinforcement_Learning/scripts/export_policies.py <checkpoint>"
        )
    return directories


def trained_observation(description: dict) -> ObservationConfiguration:
    """The observation a policy was trained on, from its policy.json. A configuration without a version was trained
    on version 1: the versions began on 2026-11-08, after them."""
    fields = dict(description["environment_configuration"]["configuration"]["observation"])
    fields.pop("class", None)
    known = {field.name for field in dataclasses.fields(ObservationConfiguration)}
    if set(fields) - known:
        raise ValueError(f"an observation this code does not know: {sorted(set(fields) - known)}")
    fields["terrain_resolution"] = tuple(fields["terrain_resolution"])
    return ObservationConfiguration(**fields)


@dataclass(frozen=True)
class Checkpoint(Agent):
    """The policy of the checkpoint at ``path`` plays the team, its most likely action. Its agents see with the
    observation it was trained on (its policy.json), unless ``observation`` says otherwise."""

    path: str

    def __post_init__(self) -> None:
        # Absolute: Ray's workers may not share the working directory.
        object.__setattr__(self, "path", str(Path(self.path).resolve()))
        if self.observation is None:
            observations = [
                trained_observation(json.loads((directory / DESCRIPTION_FILE).read_text()))
                for directory in policy_directories(Path(self.path)).values()
            ]
            if any(observation != observations[0] for observation in observations):
                raise ValueError(f"{self.path}: its policies were trained on different observations")
            object.__setattr__(self, "observation", observations[0])

    @property
    def label(self) -> str:
        return Path(self.path).name


class ExportedPolicy:
    """An exported policy (policy.onnx and policy.json): the actions of a batch of observations."""

    def __init__(self, directory: Path):
        import onnxruntime

        description = json.loads((directory / DESCRIPTION_FILE).read_text())
        self.inputs = description["inputs"]
        self.outputs = description["outputs"]
        self.observation_space = gym_space_from_dict(description["observation_space"])
        self.action_space = gym_space_from_dict(description["action_space"])
        options = onnxruntime.SessionOptions()
        # One thread: the env runners and the processes of play_games.py already share the cores.
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(directory / description["onnx_file"]), options, providers=["CPUExecutionProvider"]
        )

    def actions(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The actions of a batch, by key of the action space (a Dict: {"command": (B,), "target": (B, 2)})."""
        feed = {}
        for entry in self.inputs:
            value = batch
            for key in entry["observation_path"]:
                value = value[key]
            feed[entry["name"]] = np.asarray(value, dtype=entry["dtype"])
        values = self._session.run([entry["name"] for entry in self.outputs], feed)
        return {"/".join(entry["action_path"]): value for entry, value in zip(self.outputs, values)}


def load_policies(checkpoint: Checkpoint, observation_space) -> dict[str, ExportedPolicy]:
    """The exported policies of ``checkpoint`` by name, which must have been trained on this observation."""
    return {
        name: _load_policy(directory, observation_space)
        for name, directory in policy_directories(Path(checkpoint.path)).items()
    }


def _load_policy(directory: Path, observation_space) -> ExportedPolicy:
    policy = ExportedPolicy(directory)
    trained, played = (
        {key: space.shape for key, space in spaces.spaces.items()}
        for spaces in (policy.observation_space, observation_space)
    )
    # A policy trained with the critic's observation apart (critic_observation_once_per_alliance) has not its keys:
    # the environment's, which it does not read, do not count.
    if not any(key.startswith("critic_") for key in trained):
        played = {key: shape for key, shape in played.items() if not key.startswith("critic_")}
    if trained != played:
        differences = sorted(key for key in trained.keys() | played.keys() if trained.get(key) != played.get(key))
        raise ValueError(f"{directory} was trained on another observation; differences: {differences}")
    return policy


class CheckpointPlayers:
    """The actions of the teams played by checkpoints; ``policies``: the policy by agent name prefix, a policy giving
    the actions of a batch (ExportedPolicy); ``commander_policies``: by agent name, the policy of the agents that have
    their own."""

    def __init__(self, policies: dict[str, ExportedPolicy], commander_policies: dict[str, ExportedPolicy] | None = None):
        self._policies = policies
        self._commander_policies = commander_policies or {}

    @classmethod
    def of(cls, environment) -> "CheckpointPlayers":
        """The players of the Checkpoint teams of a ReinforcementLearningEnvironment, each on the observation of its
        team."""
        game = environment.configuration.game
        policies, commander_policies = {}, {}
        for team, controller in enumerate(game.controllers):
            if not isinstance(controller, Checkpoint):
                continue
            prefix = f"team{team}_"
            loaded = load_policies(controller, environment.observation_space(f"{prefix}unit_0"))
            if len(loaded) == 1:
                (policies[prefix],) = loaded.values()
                continue
            policies[prefix] = loaded[UNIT_POLICY]
            for agent in commander_agents(game.scenario):
                if agent.startswith(prefix):
                    commander_policies[agent] = loaded[COMMANDER_POLICY]
        return cls(policies, commander_policies)

    def plays(self, agent: str) -> bool:
        return agent.startswith(tuple(self._policies))

    def actions(self, observations: dict[str, dict]) -> dict[str, dict]:
        """The action of every agent of ``observations`` that a checkpoint plays, one batch per team and policy."""
        batches = [
            (policy, [a for a in observations if a.startswith(prefix) and a not in self._commander_policies])
            for prefix, policy in self._policies.items()
        ]
        batches += [(policy, [agent]) for agent, policy in self._commander_policies.items() if agent in observations]
        actions = {}
        for policy, agents in batches:
            if not agents:
                continue
            batch = {key: np.stack([observations[agent][key] for agent in agents]) for key in observations[agents[0]]}
            chosen = policy.actions(batch)
            for index, agent in enumerate(agents):
                actions[agent] = {"command": int(chosen["command"][index]), "target": chosen["target"][index]}
        return actions


def team_controller(team: str) -> Controller:
    """The controller named ``team``: a scripted one of beyond_all_reason_environment.controllers, with its options or
    not ("AttackNearest", "AttackNearest(move_commander=False)"), a checkpoint, or a training (its folder version_N, or
    version_N/training), for its latest checkpoint."""
    name, options = team, {}
    if written := re.fullmatch(r"(\w+)\((.*)\)", team):
        name = written[1]
        options = {option.arg: ast.literal_eval(option.value) for option in ast.parse(team, mode="eval").body.keywords}
    scripted = getattr(controllers, name, None)
    if isinstance(scripted, type) and issubclass(scripted, Controller):
        if scripted is Agent:
            raise ValueError("Agent() needs RLlib to play: a team here is a checkpoint or a scripted controller")
        return scripted(**options)
    path = Path(team)
    if (path / CHECKPOINT_FILE).exists() or (path / POLICIES).is_dir():
        return Checkpoint(path)
    # version_N/training/<trial>/ since 2026-12-21, version_N/<trial>/ before.
    training = path / "training" if (path / "training").is_dir() else path
    # Only the trial's checkpoint folders: evaluations/ holds logs named checkpoint_N_against_...
    checkpoints = sorted(
        (
            checkpoint
            for checkpoint in training.glob("*/checkpoint_*")
            if (checkpoint / CHECKPOINT_FILE).exists() or (checkpoint / POLICIES).is_dir()
        ),
        key=lambda checkpoint: checkpoint.name,
    )
    if not checkpoints:
        raise ValueError(
            f"{team} is neither a controller of beyond_all_reason_environment nor a checkpoint or training"
        )
    return Checkpoint(checkpoints[-1])


def team_outcome(informations: dict[str, dict], team: int) -> str:
    """ "victory", "defeat" or "draw" of ``team``, which agents play, from the informations of the last step of a game
    (it gives those of every agent, its dead units too)."""
    information = informations[f"team{team}_unit_0"]
    allies_defeated, enemies_defeated = bool(information["allies_defeated"]), bool(information["enemies_defeated"])
    if enemies_defeated and not allies_defeated:
        return "victory"
    return "defeat" if allies_defeated and not enemies_defeated else "draw"
