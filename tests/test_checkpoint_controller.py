"""Teams played by checkpoints, without the engine."""

from dataclasses import replace
import pytest

pytest.importorskip("ray")

from pathlib import Path  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from beyond_all_reason_environment.controllers import Agent, AttackNearest  # noqa: E402
from beyond_all_reason_environment.game import GameConfiguration  # noqa: E402
from beyond_all_reason_environment.reinforcement_learning_environment import (  # noqa: E402
    ReinforcementLearningEnvironment,
)
from beyond_all_reason_environment.reinforcement_learning_environment_configuration import (  # noqa: E402
    ObservationConfiguration,
    ReinforcementLearningEnvironmentConfiguration,
)
from beyond_all_reason_environment.scenarios import one_versus_one  # noqa: E402
from ray.rllib.core.columns import Columns  # noqa: E402

from beyond_all_reason_reinforcement_learning.architecture.beyond_all_reason_module import (  # noqa: E402
    BeyondAllReasonModule,
)
from beyond_all_reason_reinforcement_learning.checkpoint_controller import (  # noqa: E402
    CHECKPOINT_FILE,
    Checkpoint,
    CheckpointPlayers,
    load_policies,
    team_controller,
    team_outcome,
    trained_observation,
)

ACTION_SPACE = gym.spaces.Dict({"command": gym.spaces.Discrete(5), "target": gym.spaces.Box(0, 1, (2,), np.float32)})


class FakePolicy:
    """Always chooses the command of the observation's first value; records the batch it receives."""

    def actions(self, batch):
        self.batch = batch
        commands = batch["preferred"].astype(np.int64)
        return {"command": commands, "target": np.full((len(commands), 2), 0.5, np.float32)}


def observation(preferred: int) -> dict:
    return {"preferred": np.array(preferred, np.float32)}


def environment_configuration(observation_configuration=None, controllers=None):
    game = GameConfiguration(one_versus_one, controllers or [Agent(), AttackNearest()])
    return ReinforcementLearningEnvironmentConfiguration(
        game=game, observation=observation_configuration or ObservationConfiguration()
    )


def exported_checkpoint(
    directory: Path,
    observation_configuration: ObservationConfiguration,
    critic_apart=False,
    policy="shared_policy",
    seed=0,
):
    """A checkpoint folder whose policy, a small BeyondAllReasonModule trained on ``observation_configuration`` in
    version 3 (the only one the module reads), is exported as a training exports it. Returns the module.
    ``critic_apart``: trained with the critic's observation apart (critic_observation_once_per_alliance)."""
    from maxalaar_reinforcement_learning.export.policy_export import export_policy

    from beyond_all_reason_reinforcement_learning.ray_multi_agent_environment import critic_observation_space

    configuration = environment_configuration(replace(observation_configuration, version=3))
    environment = ReinforcementLearningEnvironment(configuration)
    space = environment.observation_space("team0_unit_0")
    model_config = {"d_level1": 16, "critic_d": 16, "terrain_cnn_channels": [4], "action_hidden_sizes": [16]}
    if critic_apart:
        space = gym.spaces.Dict({key: box for key, box in space.spaces.items() if not key.startswith("critic_")})
        model_config["critic_observation_space"] = critic_observation_space(configuration)
    torch.manual_seed(seed)
    module = BeyondAllReasonModule(
        observation_space=space, action_space=environment.action_space("team0_unit_0"), model_config=model_config
    )
    (directory / CHECKPOINT_FILE).parent.mkdir(parents=True, exist_ok=True)
    (directory / CHECKPOINT_FILE).touch()
    export_policy(
        module,
        directory / "policies" / policy,
        {"environment_configuration": {"configuration": configuration}},
    )
    return module


def test_a_checkpoint_is_an_agent_for_the_environment_with_an_absolute_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exported_checkpoint(tmp_path / "experiments" / "checkpoint_000012", ObservationConfiguration())
    checkpoint = Checkpoint("experiments/checkpoint_000012")
    assert isinstance(checkpoint, Agent)
    assert checkpoint.path == str(tmp_path / "experiments" / "checkpoint_000012")
    assert checkpoint.label == "checkpoint_000012"


def test_a_checkpoint_plays_its_exported_policy_on_the_observation_it_was_trained_on(tmp_path):
    trained_on = ObservationConfiguration(maximum_weapons_per_unit=1, maximum_enemy_units=3)
    module = exported_checkpoint(tmp_path, trained_on)
    checkpoint = Checkpoint(tmp_path)
    assert checkpoint.observation is not None
    assert (checkpoint.observation.maximum_weapons_per_unit, checkpoint.observation.version) == (1, 3)

    # The environment sees in version 1 with 4 weapons by default; the checkpoint's team with what it was trained on.
    environment = ReinforcementLearningEnvironment(environment_configuration(controllers=[Agent(), checkpoint]))
    space = environment.observation_space("team1_unit_0")
    assert environment.observation_space("team0_unit_0")["self_weapons"].shape[0] == 4
    assert space["actor_self_weapons"].shape[0] == 1
    players = CheckpointPlayers.of(environment)
    observations = {f"team1_unit_{index}": space.sample() for index in range(3)}
    for agent_observation in observations.values():
        agent_observation["command_mask"][:] = 1.0
    actions = players.actions(observations)

    batch = {key: torch.from_numpy(np.stack([o[key] for o in observations.values()])) for key in space.spaces}
    with torch.no_grad():
        inputs = module.forward_inference({Columns.OBS: batch})[Columns.ACTION_DIST_INPUTS]
    expected = module.get_inference_action_dist_cls().from_logits(inputs).to_deterministic().sample()
    assert [action["command"] for action in actions.values()] == expected["command"].tolist()
    assert np.allclose([action["target"] for action in actions.values()], expected["target"].numpy(), atol=1e-4)


def test_a_checkpoint_of_two_policies_gives_the_commander_its_own(tmp_path):
    from beyond_all_reason_environment.scenarios import combined_arms_commander_factories

    trained_on = ObservationConfiguration(maximum_weapons_per_unit=1, maximum_enemy_units=3)
    modules = {
        policy: exported_checkpoint(tmp_path, trained_on, policy=policy, seed=seed)
        for seed, policy in enumerate(("commander_policy", "unit_policy"))
    }
    game = GameConfiguration(combined_arms_commander_factories, [AttackNearest(), Checkpoint(tmp_path)])
    environment = ReinforcementLearningEnvironment(ReinforcementLearningEnvironmentConfiguration(game=game))
    space = environment.observation_space("team1_unit_0")
    observations = {f"team1_unit_{index}": space.sample() for index in (0, 1, 2, 10)}
    for agent_observation in observations.values():
        agent_observation["command_mask"][:] = 1.0
    players = CheckpointPlayers.of(environment)
    assert players.plays("team1_unit_0") and players.plays("team1_unit_10") and not players.plays("team0_unit_0")
    actions = players.actions(observations)
    assert set(actions) == set(observations)

    def target(policy: str, agent: str) -> np.ndarray:
        module = modules[policy]
        batch = {key: torch.from_numpy(observations[agent][key])[None] for key in space.spaces}
        with torch.no_grad():
            inputs = module.forward_inference({Columns.OBS: batch})[Columns.ACTION_DIST_INPUTS]
        return module.get_inference_action_dist_cls().from_logits(inputs).to_deterministic().sample()["target"][0].numpy()

    for agent, action in actions.items():
        own, other = ("commander_policy", "unit_policy") if agent == "team1_unit_0" else ("unit_policy", "commander_policy")
        assert np.allclose(action["target"], target(own, agent), atol=1e-4), agent
        assert not np.allclose(action["target"], target(other, agent), atol=1e-4), agent
    # Without its commander: the units alone are asked to decide.
    del observations["team1_unit_0"]
    assert set(players.actions(observations)) == set(observations)


def test_a_checkpoint_whose_policies_are_not_the_roles_is_refused(tmp_path):
    for policy in ("commander_policy", "another"):
        exported_checkpoint(tmp_path, ObservationConfiguration(), policy=policy)
    with pytest.raises(ValueError, match="another"):
        Checkpoint(tmp_path)


def test_a_checkpoint_without_exported_policy_says_how_to_export_it(tmp_path):
    with pytest.raises(ValueError, match="export_policies.py"):
        Checkpoint(tmp_path)


def test_a_checkpoint_of_another_observation_is_refused(tmp_path):
    exported_checkpoint(tmp_path, ObservationConfiguration(maximum_weapons_per_unit=1))
    checkpoint = Checkpoint(tmp_path, observation=ObservationConfiguration(maximum_weapons_per_unit=2, version=3))
    environment = ReinforcementLearningEnvironment(environment_configuration(controllers=[Agent(), checkpoint]))
    with pytest.raises(ValueError, match="actor_self_weapons"):
        load_policies(checkpoint, environment.observation_space("team1_unit_0"))


def test_an_observation_saved_before_the_versions_is_version_1():
    saved = {"class": "ObservationConfiguration", "maximum_ally_units": 2, "terrain_resolution": [64, 64]}
    observation = trained_observation({"environment_configuration": {"configuration": {"observation": saved}}})
    assert (observation.version, observation.maximum_ally_units, observation.terrain_resolution) == (1, 2, (64, 64))
    with pytest.raises(ValueError, match="does not know"):
        trained_observation(
            {"environment_configuration": {"configuration": {"observation": {**saved, "can_see_the_future": True}}}}
        )


def test_players_decide_for_their_teams_only():
    first, second = FakePolicy(), FakePolicy()
    players = CheckpointPlayers({"team0_": first, "team1_": second})
    actions = players.actions(
        {
            "team0_unit_0": observation(1),
            "team0_unit_2": observation(3),
            "team1_unit_1": observation(4),
            "team2_unit_0": {},
        }
    )
    assert {agent: action["command"] for agent, action in actions.items()} == {
        "team0_unit_0": 1,
        "team0_unit_2": 3,
        "team1_unit_1": 4,
    }
    assert len(first.batch["preferred"]) == 2 and len(second.batch["preferred"]) == 1
    assert all(ACTION_SPACE["target"].contains(action["target"]) for action in actions.values())
    assert players.plays("team1_unit_0") and not players.plays("team2_unit_0")
    assert not CheckpointPlayers({"team1_": first}).plays("team10_unit_0")


def test_a_team_without_a_living_unit_is_not_asked_to_decide():
    policy = FakePolicy()
    assert CheckpointPlayers({"team1_": policy}).actions({"team0_unit_0": observation(0)}) == {}
    assert not hasattr(policy, "batch")


def test_a_team_is_a_scripted_controller_a_checkpoint_or_the_latest_of_a_training(tmp_path):
    assert team_controller("AttackNearest") == AttackNearest()
    assert team_controller("AttackNearest(move_commander=False)") == AttackNearest(move_commander=False)
    checkpoint = tmp_path / "checkpoint_000003"
    exported_checkpoint(checkpoint, ObservationConfiguration())
    assert team_controller(str(checkpoint)) == Checkpoint(checkpoint)
    for trial, name in (
        ("trial_a", "checkpoint_000009"),
        ("trial_a", "checkpoint_000010"),
        ("trial_b", "checkpoint_000002"),
    ):
        exported_checkpoint(tmp_path / "version_0" / trial / name, ObservationConfiguration())
    assert team_controller(str(tmp_path / "version_0")).path.endswith("trial_a/checkpoint_000010")
    # The library's layout since 2026-12-21: the training in version_N/training/, its evaluations beside it.
    exported_checkpoint(tmp_path / "version_1" / "training" / "trial_a" / "checkpoint_000004", ObservationConfiguration())
    (tmp_path / "version_1" / "evaluations").mkdir()
    (tmp_path / "version_1" / "evaluations" / "checkpoint_000009_against_attack_nearest.log").touch()
    for training in (tmp_path / "version_1", tmp_path / "version_1" / "training"):
        assert team_controller(str(training)).path.endswith("training/trial_a/checkpoint_000004")
    with pytest.raises(ValueError, match="needs RLlib"):
        team_controller("Agent")
    with pytest.raises(ValueError, match="neither"):
        team_controller(str(tmp_path / "nothing_here"))


def test_a_checkpoint_received_from_another_machine_holds_its_policies_only(tmp_path):
    # synchronize.py sends the exported policies, not RLlib's files.
    checkpoint = tmp_path / "version_4" / "trial_a" / "checkpoint_000469"
    exported_checkpoint(checkpoint, ObservationConfiguration())
    (checkpoint / CHECKPOINT_FILE).unlink()
    assert team_controller(str(checkpoint)) == Checkpoint(checkpoint)
    assert team_controller(str(tmp_path / "version_4")) == Checkpoint(checkpoint)


def test_the_outcome_is_seen_from_the_team():
    def informations(allies_defeated: bool, enemies_defeated: bool) -> dict:
        return {"team1_unit_0": {"allies_defeated": allies_defeated, "enemies_defeated": enemies_defeated}}

    assert team_outcome(informations(False, True), 1) == "victory"
    assert team_outcome(informations(True, False), 1) == "defeat"
    assert team_outcome(informations(False, False), 1) == "draw"
    assert team_outcome(informations(True, True), 1) == "draw"


def test_a_policy_trained_with_the_critic_apart_plays_where_the_observation_has_the_critics_keys(tmp_path):
    exported_checkpoint(tmp_path, ObservationConfiguration(maximum_weapons_per_unit=1), critic_apart=True)
    checkpoint = Checkpoint(tmp_path)
    environment = ReinforcementLearningEnvironment(environment_configuration(controllers=[Agent(), checkpoint]))
    played = environment.observation_space("team1_unit_0")
    assert any(key.startswith("critic_") for key in played.spaces)  # the environment gives them, unread
    policy = load_policies(checkpoint, played)["shared_policy"]
    assert not any(entry["name"].startswith("critic_") for entry in policy.inputs)
