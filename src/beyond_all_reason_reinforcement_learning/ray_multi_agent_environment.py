"""RLlib MultiAgentEnv wrapper for ReinforcementLearningEnvironment.

Thin adapter: no business logic, pure delegation. Configuration is passed via
``env_config["configuration"]`` (a ReinforcementLearningEnvironmentConfiguration instance);
falls back to defaults if absent. A ``render_mode`` in env_config (any value, as RLlib evaluation passes it)
opens the game window, like the Godot environments, at ``env_config["game_speed"]`` (a multiple of real time) or at
the graphical speed (real time); in the window, Alt+= and Alt+- change it. The other keys named like a field of
GraphicsConfiguration set it for the window: interface ("complete", "reduced", "cinematic"), hidden_widgets,
video_path (record a video), video_frame_rate... ``"video": true`` records into videos/<experimentation_name>_<n>.mp4
(n following the videos already there; experimentation_name: given by display_episodes.py, "video" otherwise),
relative to the working directory (the repository root). From display_episodes.py:
``--environment_configuration '{"game_speed": 2, "interface": "cinematic", "video": true}'``.

All agents share the same observation and action spaces (homogeneous, shared policy).
Each agent's infos give its alliance (critic_group) and the decision step counted from the reset (critic_time), for a
critic per alliance (Maxalaar_Reinforcement_Learning's group_critic).
An agent whose unit dies stops acting. By default it stays in the episode: RLlib keeps its last action hanging, adds
up its rewards and completes that step at the end of the episode, so the whole team shares the victory or the defeat
(this needs batch_mode "complete_episodes": a cut episode drops the hanging actions). With
``env_config["terminate_dead_agents"]`` (for a critic per alliance, whose advantage of the alliance already holds what
follows a death), it is terminated at once, with the environment's observation of a dead unit and its alliance's reward and infos of that step.
``__all__`` is set once no agent is left: in truncations when the time limit ended the episode, otherwise in
terminations (one side defeated).

The teams with a Checkpoint controller are played here: RLlib only sees the agents of the Agent() teams.
"""

from dataclasses import fields, replace
from pathlib import Path

from beyond_all_reason_environment.engine_configuration import GraphicsConfiguration
from beyond_all_reason_environment.reinforcement_learning_environment import ReinforcementLearningEnvironment
from beyond_all_reason_environment.reinforcement_learning_environment_configuration import (
    ReinforcementLearningEnvironmentConfiguration,
)
from beyond_all_reason_environment.video_recording import next_video_path
from ray.rllib import MultiAgentEnv

from beyond_all_reason_reinforcement_learning.checkpoint_controller import CheckpointPlayers

# Where "video": true records, relative to the working directory (the repository root, see .gitignore).
VIDEOS_DIRECTORY = Path("videos")
# Keys of env_config that set the window, with render_mode.
GRAPHICS_FIELDS = {field.name for field in fields(GraphicsConfiguration)}


def window_configuration(
    configuration: ReinforcementLearningEnvironmentConfiguration, env_config: dict
) -> ReinforcementLearningEnvironmentConfiguration:
    """``configuration``, with the game window if ``env_config`` asks to render (to watch a trained policy), at the
    speed asked or the graphical one."""
    if env_config.get("render_mode") is None:
        return configuration
    speed = env_config.get("game_speed")
    graphics = {
        key: tuple(value) if key == "hidden_widgets" else value
        for key, value in env_config.items()
        if key in GRAPHICS_FIELDS
    }
    if env_config.get("video") and "video_path" not in graphics:
        name = env_config.get("experimentation_name") or "video"
        graphics["video_path"] = next_video_path(VIDEOS_DIRECTORY, name)
    engine = configuration.engine
    return replace(
        configuration,
        engine=replace(
            engine,
            speed=None if speed is None else float(speed),
            graphics=replace(engine.graphics, **{**graphics, "show": True}),
        ),
    )


class RayMultiAgentEnvironment(MultiAgentEnv):
    def __init__(self, env_config=None):
        super().__init__()
        env_config = env_config or {}
        configuration = env_config.get("configuration") or ReinforcementLearningEnvironmentConfiguration()
        self._env = ReinforcementLearningEnvironment(window_configuration(configuration, env_config))
        self._checkpoint_players = CheckpointPlayers.of(self._env)
        self._observations = {}
        self._terminate_dead_agents = bool(env_config.get("terminate_dead_agents", False))
        self._time = 0
        self._playing: set = set()  # the agents of RLlib not terminated yet
        allyteams = self._env.configuration.game.scenario.allyteams
        self._alliance = {
            agent: allyteams[team] for agent, team in zip(self._env.possible_agents, self._env.agent_teams, strict=True)
        }
        self.possible_agents = [
            agent for agent in self._env.possible_agents if not self._checkpoint_players.plays(agent)
        ]
        # Each team of agents sees with its own observation (Agent(observation=...)); those RLlib trains share one
        # policy, hence one observation.
        self.observation_spaces = {agent: self._env.observation_space(agent) for agent in self.possible_agents}
        self.action_spaces = {agent: self._env.action_space(agent) for agent in self.possible_agents}
        spaces = list(self.observation_spaces.values())
        if any(space != spaces[0] for space in spaces):
            raise ValueError(
                "the teams of agents trained together share one policy: they need the same observation, give "
                "Agent(observation=...) only to the teams a checkpoint plays"
            )

    def _for_rllib(self, values: dict) -> dict:
        """``values`` without the agents the checkpoints play."""
        return {agent: value for agent, value in values.items() if not self._checkpoint_players.plays(agent)}

    def _with_critic_keys(self, infos: dict) -> dict:
        """Each agent's infos with its alliance and the decision step (critic_group, critic_time)."""
        return {
            agent: {**information, "critic_group": self._alliance[agent], "critic_time": self._time}
            for agent, information in infos.items()
        }

    def reset(self, *, seed=None, options=None):
        self._observations, infos = self._env.reset(seed=seed, options=options)
        self._time = 0
        observations = self._for_rllib(self._observations)
        self._playing = set(observations)
        return observations, self._with_critic_keys(self._for_rllib(infos))

    def step(self, action_dict):
        actions = {**action_dict, **self._checkpoint_players.actions(self._observations)}
        self._observations, rewards, terminations, truncations, infos = self._env.step(actions)
        self._time += 1
        observations = self._for_rllib(self._observations)
        rewards, terminations, truncations, infos = map(self._for_rllib, (rewards, terminations, truncations, infos))
        # A dead unit does not end the episode: only when the environment has no agent left.
        over = not self._env.agents
        if self._terminate_dead_agents:
            observations, rewards, terminations, truncations, infos = self._terminating_the_dead(
                observations, rewards, terminations, truncations, infos, over
            )
        truncations["__all__"] = over and any(truncations.values())
        terminations["__all__"] = over and not truncations["__all__"]
        return observations, rewards, terminations, truncations, self._with_critic_keys(infos)

    def _terminating_the_dead(self, observations, rewards, terminations, truncations, infos, over):
        """The agents whose unit died at this step terminated at once; the agents terminated before left out."""
        dead = self._playing - set(observations)  # died now (at the end of the episode, every agent is reported)
        by_alliance = {self._alliance[agent]: information for agent, information in infos.items()}
        # The environment's own observation of a dead unit: zeros, but its command_mask (a mask of zeros would make
        # every logit -inf, whose NaN gradients reach the weights through the masked rows of the loss).
        final = self._env.final_observations(sorted(dead)) if dead else {}
        for agent in dead:
            observations[agent] = final[agent]
            terminations[agent] = True
            # Its alliance's infos of this step (who won, counted from its side), or its own last ones.
            infos[agent] = by_alliance.get(self._alliance[agent], {})
        playing = self._playing
        self._playing = set() if over else playing - dead
        keep = playing  # the agents RLlib still follows: those alive before this step
        return tuple({agent: value for agent, value in values.items() if agent in keep} for values in (
            observations, rewards, terminations, truncations, infos))

    def close(self):
        self._env.close()
