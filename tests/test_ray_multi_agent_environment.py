"""RLlib adapter: when the episode ends for every agent (__all__), without the engine."""

import pytest

pytest.importorskip("ray")

import numpy as np  # noqa: E402
from beyond_all_reason_environment.engine_configuration import GRAPHICAL_SPEED, HEADLESS_SPEED  # noqa: E402

from beyond_all_reason_reinforcement_learning.checkpoint_controller import CheckpointPlayers  # noqa: E402
from beyond_all_reason_reinforcement_learning.ray_multi_agent_environment import (  # noqa: E402
    RayMultiAgentEnvironment,
    group_observation_key_spaces,
)


class ScriptedEnvironment:
    """Stands for ReinforcementLearningEnvironment: each step plays the next (terminations, truncations, agents
    left)."""

    def __init__(self, steps):
        self.agents = ["a", "b"]
        self._steps = iter(steps)

    def step(self, actions):
        terminations, truncations, self.agents = next(self._steps)
        done = {**terminations, **truncations}
        return {agent: None for agent in done}, {agent: 0.0 for agent in done}, terminations, truncations, {}


def adapter(
    steps, players=None, environment_class=None, terminate_dead_agents=False, critic_apart=False, terrain_apart=False
) -> RayMultiAgentEnvironment:
    environment = RayMultiAgentEnvironment.__new__(RayMultiAgentEnvironment)
    environment._env = (environment_class or ScriptedEnvironment)(steps)
    environment._checkpoint_players = players or CheckpointPlayers({})
    environment._observations = {}
    environment._terminate_dead_agents = terminate_dead_agents
    environment._critic_apart = critic_apart
    environment._terrain_apart = terrain_apart
    environment._time = 0
    environment._playing = set(environment._env.agents)
    environment._env.allyteam_of = {"a": 0, "b": 1, "c": 0, "team1_unit_0": 1}.__getitem__
    return environment


class ReportingEnvironment:
    """Stands for ReinforcementLearningEnvironment as it reports: the living agents' observations and infos, every
    agent's reward; every agent once the episode is over."""

    def __init__(self, steps):
        self.agents = ["a", "b", "c"]
        self._steps = iter(steps)

    def final_observations(self, agents):
        return {agent: {"x": np.zeros(1, np.float32), "command_mask": np.ones(2, np.float32)} for agent in agents}

    def step(self, actions):
        self.agents, rewards, done = next(self._steps)
        reporting = ["a", "b", "c"] if not self.agents else self.agents
        observations = {agent: {"x": np.ones(1, np.float32)} for agent in reporting}
        infos = {agent: {"enemies_defeated": agent != "b" and done} for agent in reporting}
        everyone = dict.fromkeys(["a", "b", "c"], done)
        return observations, rewards, everyone, dict.fromkeys(["a", "b", "c"], False), infos


def test_a_dead_agent_can_be_terminated_at_once_with_its_alliances_reward_and_infos():
    environment = adapter(
        [
            (["b", "c"], {"a": 0.25, "b": -0.25, "c": 0.25}, False),  # a's unit dies
            ([], {"a": 1.0, "b": -1.0, "c": 1.0}, True),  # its alliance wins: every agent reported again
        ],
        environment_class=ReportingEnvironment,
        terminate_dead_agents=True,
    )

    observations, rewards, terminations, truncations, infos = environment.step({"a": 0, "b": 0, "c": 0})
    assert set(observations) == {"a", "b", "c"} and observations["a"]["x"].tolist() == [0.0]
    assert observations["a"]["command_mask"].any()  # the environment's observation of a dead unit
    assert terminations == {"a": True, "b": False, "c": False, "__all__": False}
    assert rewards["a"] == 0.25  # its alliance's reward of the step
    assert infos["a"] == {"enemies_defeated": False, "critic_group": 0, "critic_time": 1}  # c's, its ally
    assert infos["b"]["critic_group"] == 1

    observations, rewards, terminations, truncations, infos = environment.step({"b": 0, "c": 0})
    # a, terminated before, is no longer reported, though the environment reports every agent at the end.
    assert set(observations) == set(rewards) == {"b", "c"}
    assert terminations == {"b": True, "c": True, "__all__": True}
    assert infos["c"]["critic_time"] == 2


def test_rllib_does_not_see_the_agents_a_checkpoint_plays():
    class Players(CheckpointPlayers):
        def actions(self, observations):
            return {agent: "played by the checkpoint" for agent in observations if self.plays(agent)}

    environment = adapter(
        [
            ({"a": False, "team1_unit_0": False}, {"a": False, "team1_unit_0": False}, ["a", "team1_unit_0"]),
            ({"a": True, "team1_unit_0": True}, {"a": False, "team1_unit_0": False}, []),
        ],
        Players({"team1_": None}),
    )
    received = []
    step = environment._env.step
    environment._env.step = lambda actions: (received.append(actions), step(actions))[1]
    observations, rewards, terminations, truncations, _ = environment.step({"a": "played by RLlib"})
    assert received == [{"a": "played by RLlib"}]
    assert set(observations) == set(rewards) == {"a"}
    assert terminations == {"a": False, "__all__": False} and truncations == {"a": False, "__all__": False}
    # The observations of the step before give the checkpoint's next action.
    _, _, terminations, _, _ = environment.step({"a": "played by RLlib"})
    assert received[1] == {"a": "played by RLlib", "team1_unit_0": "played by the checkpoint"}
    assert terminations == {"a": True, "__all__": True}


def test_the_death_of_one_agent_does_not_end_the_episode():
    environment = adapter(
        [
            ({"a": True, "b": False}, {"a": False, "b": False}, ["b"]),  # a's unit dies
            ({"b": True}, {"b": False}, []),  # b wins or dies: the episode is over
        ]
    )
    _, _, terminations, truncations, _ = environment.step({"a": {}, "b": {}})
    assert terminations == {"a": True, "b": False, "__all__": False}
    assert truncations["__all__"] is False
    _, _, terminations, truncations, _ = environment.step({"b": {}})
    assert terminations["__all__"] is True and truncations["__all__"] is False


def test_the_time_limit_truncates_the_episode():
    environment = adapter([({"a": False, "b": False}, {"a": True, "b": True}, [])])
    _, _, terminations, truncations, _ = environment.step({"a": {}, "b": {}})
    assert truncations["__all__"] is True and terminations["__all__"] is False


def test_a_render_mode_opens_the_game_window_at_the_graphical_speed():
    # As RLlib's evaluation passes it (display_episodes.py of Maxalaar_Reinforcement_Learning); no engine starts here.
    watched = RayMultiAgentEnvironment({"render_mode": "rgb_array"})._env.configuration.engine
    assert watched.graphics.show and watched.effective_speed == GRAPHICAL_SPEED
    trained = RayMultiAgentEnvironment({})._env.configuration.engine
    assert not trained.graphics.show and trained.effective_speed == HEADLESS_SPEED


def test_rllib_gives_a_dead_agent_the_team_outcome_on_its_last_action():
    """The contract of ReinforcementLearningEnvironment.step on a real MultiAgentEpisode: an agent stops having
    observations, and its last action is completed at the end of the episode with the team's reward."""
    from gymnasium import spaces
    from ray.rllib.env.multi_agent_episode import MultiAgentEpisode

    space = spaces.Box(-1.0, 1.0, (1,))
    agents = ["alive", "dead"]
    episode = MultiAgentEpisode(
        observation_space=dict.fromkeys(agents, space), action_space=dict.fromkeys(agents, space)
    )
    observation = [0.0]
    not_done = dict.fromkeys(agents, False)
    episode.add_env_reset(observations=dict.fromkeys(agents, observation), infos=dict.fromkeys(agents, {}))
    # The unit of "dead" dies during this step: no observation, not terminated.
    episode.add_env_step(
        observations={"alive": observation},
        actions=dict.fromkeys(agents, [0.0]),
        rewards=dict.fromkeys(agents, 0.0),
        terminateds=not_done,
        truncateds=not_done,
    )
    assert len(episode.agent_episodes["dead"]) == 0
    episode.add_env_step(
        observations={"alive": observation},
        actions={"alive": [0.0]},
        rewards=dict.fromkeys(agents, 0.0),
        terminateds=not_done,
        truncateds=not_done,
    )
    # The team wins: the last step gives every agent its observation, reward and end.
    episode.add_env_step(
        observations=dict.fromkeys(agents, observation),
        actions={"alive": [0.0]},
        rewards=dict.fromkeys(agents, 1.0),
        terminateds={**dict.fromkeys(agents, True), "__all__": True},
        truncateds={**not_done, "__all__": False},
    )
    dead = episode.agent_episodes["dead"]
    assert dead.is_terminated and len(dead) == 1 and list(dead.get_rewards()) == [1.0]
    assert list(episode.agent_episodes["alive"].get_rewards()) == [0.0, 0.0, 1.0]


def test_rllib_accepts_a_dead_agent_at_the_time_limit():
    """A draw: the last step gives the dead agent an observation too, which RLlib asks for at a truncation."""
    from gymnasium import spaces
    from ray.rllib.env.multi_agent_episode import MultiAgentEpisode

    space = spaces.Box(-1.0, 1.0, (1,))
    agents = ["alive", "dead"]
    episode = MultiAgentEpisode(
        observation_space=dict.fromkeys(agents, space), action_space=dict.fromkeys(agents, space)
    )
    observation = [0.0]
    not_done = dict.fromkeys(agents, False)
    episode.add_env_reset(observations=dict.fromkeys(agents, observation), infos=dict.fromkeys(agents, {}))
    episode.add_env_step(
        observations={"alive": observation},
        actions=dict.fromkeys(agents, [0.0]),
        rewards=dict.fromkeys(agents, 0.0),
        terminateds=not_done,
        truncateds=not_done,
    )
    episode.add_env_step(
        observations=dict.fromkeys(agents, observation),
        actions={"alive": [0.0]},
        rewards=dict.fromkeys(agents, 0.0),
        terminateds={**not_done, "__all__": False},
        truncateds={**dict.fromkeys(agents, True), "__all__": True},
    )
    assert episode.is_done and len(episode.agent_episodes["dead"]) == 1
    assert list(episode.agent_episodes["dead"].get_rewards()) == [0.0]


def versus(second_team) -> dict:
    from beyond_all_reason_environment.controllers import Agent
    from beyond_all_reason_environment.game import GameConfiguration
    from beyond_all_reason_environment.reinforcement_learning_environment_configuration import (
        ReinforcementLearningEnvironmentConfiguration,
    )
    from beyond_all_reason_environment.scenarios import one_versus_one

    game = GameConfiguration(one_versus_one, [Agent(), second_team])
    return {"configuration": ReinforcementLearningEnvironmentConfiguration(game=game)}


def test_a_checkpoint_plays_with_the_observation_it_was_trained_on(monkeypatch):
    from beyond_all_reason_environment.reinforcement_learning_environment_configuration import ObservationConfiguration

    import beyond_all_reason_reinforcement_learning.checkpoint_controller as checkpoint_controller

    loaded = []
    monkeypatch.setattr(checkpoint_controller, "_load_policy", lambda directory, space: loaded.append(space))
    monkeypatch.setattr(checkpoint_controller, "policy_directories", lambda path: {"shared_policy": path})
    opponent = checkpoint_controller.Checkpoint("old", observation=ObservationConfiguration(maximum_weapons_per_unit=1))

    environment = RayMultiAgentEnvironment(versus(opponent))

    assert environment.possible_agents == ["team0_unit_0"]
    assert environment.observation_spaces["team0_unit_0"]["self_weapons"].shape[0] == 4
    assert [space["self_weapons"].shape[0] for space in loaded] == [1]


def test_the_units_built_have_an_agent_among_the_possible_ones():
    from beyond_all_reason_environment.controllers import Agent, AttackNearest
    from beyond_all_reason_environment.game import GameConfiguration
    from beyond_all_reason_environment.reinforcement_learning_environment_configuration import (
        ReinforcementLearningEnvironmentConfiguration,
    )
    from beyond_all_reason_environment.scenarios import combined_arms_commander_factories

    from beyond_all_reason_reinforcement_learning.policies import policy_mapping

    for controllers, agents in (
        ([Agent(), Agent()], ["team0_unit_0", "team1_unit_0", "team0_unit_1", "team1_unit_1"]),
        ([AttackNearest(), Agent()], ["team1_unit_0", "team1_unit_1"]),
    ):
        game = GameConfiguration(combined_arms_commander_factories, controllers)
        configuration = ReinforcementLearningEnvironmentConfiguration(game=game)
        environment = RayMultiAgentEnvironment({"configuration": configuration})
        assert environment.possible_agents == agents
        assert set(environment.observation_spaces) == set(environment.action_spaces) == set(agents)
        policy_of = policy_mapping(game.scenario)
        # Placed: the commander alone. Whatever RLlib gives besides the agent's name.
        assert [policy_of(agent, None, worker=1) for agent in agents] == (
            ["commander_policy"] * (len(agents) // 2) + ["unit_policy"] * (len(agents) // 2)
        )


def test_the_teams_rllib_trains_together_need_one_observation():
    from beyond_all_reason_environment.controllers import Agent
    from beyond_all_reason_environment.reinforcement_learning_environment_configuration import ObservationConfiguration

    with pytest.raises(ValueError, match="same observation"):
        RayMultiAgentEnvironment(versus(Agent(observation=ObservationConfiguration(maximum_weapons_per_unit=1))))


class ReportingWithCriticEnvironment(ReportingEnvironment):
    """ReportingEnvironment whose observations hold the critic's keys (observation version 3): an alliance's counts are
    zeros in a dead unit's observation."""

    def _with_critic(self, observation: dict, alive: bool) -> dict:
        counts = np.full(3, float(alive), np.float32)
        return {
            **observation,
            "context": np.ones(2),
            "terrain": np.ones((2, 2, 4)),
            "critic_ally_alliance_counts": counts,
            "critic_value": np.ones(1),
        }

    def final_observations(self, agents):
        return {agent: self._with_critic(observation, False) for agent, observation in super().final_observations(agents).items()}

    def step(self, actions):
        observations, *rest = super().step(actions)
        return ({agent: self._with_critic(observation, True) for agent, observation in observations.items()}, *rest)


def test_the_critics_observation_can_go_once_per_alliance_in_a_living_agents_infos():
    environment = adapter(
        [(["b", "c"], {"a": 0.25, "b": -0.25, "c": 0.25}, False)],  # a's unit dies
        environment_class=ReportingWithCriticEnvironment,
        terminate_dead_agents=True,
        critic_apart=True,
    )
    observations, _, terminations, _, infos = environment.step({"a": 0, "b": 0, "c": 0})
    assert terminations["a"] and set(observations) == {"a", "b", "c"}
    # No agent's observation keeps the critic's keys; the actor's shared ones stay.
    assert all("context" in o and not any(key.startswith("critic_") for key in o) for o in observations.values())
    # The critic's observation once per alliance: c's for alliance 0 (a's unit is dead), b's for alliance 1.
    assert "critic_observation" not in infos["a"]
    assert set(infos["c"]["critic_observation"]) == {"context", "terrain", "critic_ally_alliance_counts", "critic_value"}
    assert "critic_observation" in infos["b"]


def test_the_terrain_can_go_once_per_alliance_with_the_critics_observation():
    environment = adapter(
        [(["b", "c"], {"a": 0.25, "b": -0.25, "c": 0.25}, False)],
        environment_class=ReportingWithCriticEnvironment,
        terminate_dead_agents=True,
        critic_apart=True,
        terrain_apart=True,
    )
    observations, _, _, _, infos = environment.step({"a": 0, "b": 0, "c": 0})
    assert all("terrain" not in observation and "context" in observation for observation in observations.values())
    assert "terrain" in infos["c"]["critic_observation"] and "terrain" in infos["b"]["critic_observation"]


def test_the_agents_observation_space_loses_the_critics_keys_when_they_go_apart():
    from beyond_all_reason_environment.controllers import Agent
    from beyond_all_reason_environment.game import GameConfiguration
    from beyond_all_reason_environment.reinforcement_learning_environment_configuration import (
        ObservationConfiguration,
        ReinforcementLearningEnvironmentConfiguration,
    )
    from beyond_all_reason_environment.scenarios import one_versus_one

    def configuration(version: int):
        return ReinforcementLearningEnvironmentConfiguration(
            game=GameConfiguration(one_versus_one, [Agent(), Agent()]), observation=ObservationConfiguration(version=version)
        )

    environment = RayMultiAgentEnvironment(
        {"configuration": configuration(3), "critic_observation_once_per_alliance": True}
    )
    space = environment.observation_spaces["team0_unit_0"]
    assert "actor_self_chassis" in space.spaces and not any(key.startswith("critic_") for key in space.spaces)
    with pytest.raises(ValueError, match="version 3"):
        RayMultiAgentEnvironment({"configuration": configuration(2), "critic_observation_once_per_alliance": True})

    environment = RayMultiAgentEnvironment(
        {"configuration": configuration(3), "critic_observation_once_per_alliance": True, "terrain_once_per_alliance": True}
    )
    assert "terrain" not in environment.observation_spaces["team0_unit_0"].spaces
    assert set(group_observation_key_spaces(configuration(3))) == {"terrain"}
    with pytest.raises(ValueError, match="needs critic_observation_once_per_alliance"):
        RayMultiAgentEnvironment({"configuration": configuration(3), "terrain_once_per_alliance": True})


def test_a_unit_built_during_the_game_is_an_agent_of_its_alliances_critic():
    """An agent born during the episode, on a real MultiAgentEpisode: its first observation at its birth, its death
    terminated at once, and the critic of its alliance at the same time steps as the others'."""
    from ray.rllib.env.multi_agent_episode import MultiAgentEpisode

    from maxalaar_reinforcement_learning.group_critic.group_critic_table import CRITIC_INDEX_COLUMN, group_layout

    class BuildingEnvironment(ReportingEnvironment):
        """b and c at the start; "a" is born at the first step, dies at the third; a, b, c reported at the end."""

        def step(self, actions):
            before = set(self.agents)
            observations, rewards, terminations, truncations, infos = super().step(actions)
            if "a" in observations and "a" not in before and self.agents:  # born: no reward
                rewards, terminations, truncations = (
                    {agent: value for agent, value in values.items() if agent != "a"}
                    for values in (rewards, terminations, truncations)
                )
            return observations, rewards, terminations, truncations, infos

    nothing = {"a": 0.0, "b": 0.0, "c": 0.0}
    environment = adapter(
        [
            (["a", "b", "c"], nothing, False),
            (["a", "b", "c"], nothing, False),
            (["b", "c"], nothing, False),
            ([], {"a": 1.0, "b": -1.0, "c": 1.0}, True),
        ],
        environment_class=BuildingEnvironment,
        terminate_dead_agents=True,
    )
    environment._env.agents = ["b", "c"]
    environment._playing = {"b", "c"}

    episode = MultiAgentEpisode(agent_to_module_mapping_fn=lambda agent, episode, **kwargs: "policy")
    observations = {agent: {"x": np.ones(1, np.float32)} for agent in ("b", "c")}
    infos = {agent: {"critic_group": environment._env.allyteam_of(agent), "critic_time": 0} for agent in ("b", "c")}
    episode.add_env_reset(observations=observations, infos=infos)
    while not episode.is_done:
        actions = dict.fromkeys(episode.get_agents_to_act(), 0)
        observations, rewards, terminations, truncations, infos = environment.step(actions)
        episode.add_env_step(observations, actions, rewards, infos, terminateds=terminations, truncateds=truncations)
    lengths = {agent: len(agent_episode) for agent, agent_episode in episode.agent_episodes.items()}
    assert lengths == {"a": 2, "b": 4, "c": 4}
    assert episode.agent_episodes["a"].is_terminated

    rows = [
        (information["critic_group"], information["critic_time"], False, True)
        for agent in ("a", "c")
        for information in episode.agent_episodes[agent].get_infos(slice(0, lengths[agent]))
    ]
    # Born at time 1: its two actions are those of its alliance (c) at the times 1 and 2.
    index = group_layout(rows)[CRITIC_INDEX_COLUMN]
    assert index[:2].tolist() == index[3:5].tolist() and len(set(index.tolist())) == 4
