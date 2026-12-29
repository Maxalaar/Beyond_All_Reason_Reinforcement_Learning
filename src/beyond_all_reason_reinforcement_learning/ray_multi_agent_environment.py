"""RLlib MultiAgentEnv wrapper for ReinforcementLearningEnvironment.

Thin adapter: no business logic, pure delegation. Configuration is passed via
``env_config["configuration"]`` (a ReinforcementLearningEnvironmentConfiguration instance);
falls back to defaults if absent. A ``render_mode`` in env_config (any value, as RLlib evaluation passes it)
opens the game window, like the Godot environments, at ``env_config["game_speed"]`` (a multiple of real time) or at
the graphical speed (real time); in the window, Alt+= and Alt+- change it. The other keys named like a field of
GraphicsConfiguration set it for the window: interface ("complete", "reduced", "cinematic"), hidden_widgets,
video_path (record a video), video_frame_rate... ``"video": true`` records each game into
videos/<experimentation_name>_<date and time>.mp4 (experimentation_name: given by display_episodes.py, "video" otherwise),
relative to the working directory (the repository root). From display_episodes.py:
``--environment_configuration '{"game_speed": 2, "interface": "cinematic", "video": true}'``.

All agents share the same observation and action spaces, whatever their policy (one for all, or the commander's apart:
policies.py).
Each agent's infos give its alliance (critic_group) and the decision step counted from the reset (critic_time), for a
critic per alliance (Maxalaar_Reinforcement_Learning's group_critic).
An agent whose unit dies stops acting. By default it stays in the episode: RLlib keeps its last action hanging, adds
up its rewards and completes that step at the end of the episode, so the whole team shares the victory or the defeat
(this needs batch_mode "complete_episodes": a cut episode drops the hanging actions). With
``env_config["terminate_dead_agents"]`` (for a critic per alliance, whose advantage of the alliance already holds what
follows a death), it is terminated at once, with the environment's observation of a dead unit and its alliance's
reward and infos of that step.
A unit built during the game is an agent that appears at that step, with an observation and infos and no reward: RLlib
starts its episode there, and its critic_time is the alliance's, like the others'.
``__all__`` is set once no agent is left: in truncations when the time limit ended the episode, otherwise in
terminations (one side defeated).

With ``env_config["critic_observation_once_per_alliance"]`` (observation version 3), the agents' observations lose
the critic's keys (critic_*), and the critic's observation (its keys, the context and the terrain) goes once per
alliance and decision step in the infos of a living agent of that alliance (critic_observation), so that RLlib stores
it once per alliance: for Maxalaar_Reinforcement_Learning's group_critic, the module given
critic_observation_space(configuration) as its model_config["critic_observation_space"].
With ``env_config["terrain_once_per_alliance"]`` too, the agents' observations also lose the terrain (64 kB of a unit's
~78 kB, the same for every unit of an alliance), which the critic's observation of the alliance already holds: the
library puts it back for the policy (group_critic/group_observation.py), given
group_observation_key_spaces(configuration) as configuration.group_observation_key_spaces.

The teams with a Checkpoint controller are played here: RLlib only sees the agents of the Agent() teams.
"""

from dataclasses import fields, replace
from pathlib import Path

from beyond_all_reason_environment.engine_configuration import GraphicsConfiguration
from beyond_all_reason_environment.reinforcement_learning_environment import ReinforcementLearningEnvironment
from beyond_all_reason_environment.reinforcement_learning_environment_configuration import (
    ReinforcementLearningEnvironmentConfiguration,
)
from beyond_all_reason_environment.video_recording import dated_video_path
from gymnasium import spaces
from ray.rllib import MultiAgentEnv

from beyond_all_reason_reinforcement_learning.checkpoint_controller import CheckpointPlayers
from beyond_all_reason_reinforcement_learning.policies import first_built_agents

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
        graphics["video_path"] = dated_video_path(VIDEOS_DIRECTORY, name)
    engine = configuration.engine
    return replace(
        configuration,
        engine=replace(
            engine,
            speed=None if speed is None else float(speed),
            graphics=replace(engine.graphics, **{**graphics, "show": True}),
        ),
    )


# The keys of the critic's observation besides its own (critic_*): those the actor and the critic share.
SHARED_KEYS = ("context", "terrain")


def _is_critic_key(key: str) -> bool:
    return key.startswith("critic_")


def critic_observation_space(configuration: ReinforcementLearningEnvironmentConfiguration) -> spaces.Dict:
    """The critic's observation when it comes apart, once per alliance (critic_observation_once_per_alliance): its
    keys, the context and the terrain. For the module's model_config["critic_observation_space"]."""
    environment = ReinforcementLearningEnvironment(configuration)
    full = environment.observation_space(environment.possible_agents[0])
    return spaces.Dict({key: box for key, box in full.spaces.items() if _is_critic_key(key) or key in SHARED_KEYS})


# The keys of the agents' observations that terrain_once_per_alliance leaves to the critic's observation of the alliance.
ALLIANCE_KEYS = ("terrain",)


def group_observation_key_spaces(configuration: ReinforcementLearningEnvironmentConfiguration) -> dict:
    """The spaces of the keys terrain_once_per_alliance leaves out (ALLIANCE_KEYS): for the library's
    configuration.group_observation_key_spaces."""
    space = critic_observation_space(configuration)
    return {key: space[key] for key in ALLIANCE_KEYS}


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
        self.possible_agents = [
            agent for agent in self._env.possible_agents if not self._checkpoint_players.plays(agent)
        ]
        # And one of the units built during the game, the first of each team with factories: RLlib asks the possible
        # agents for the spaces of each policy, and no unit placed may have the policy of the units built (policies.py).
        built = first_built_agents(self._env)
        self.possible_agents += [agent for agent in built if not self._checkpoint_players.plays(agent)]
        placed = {agent: built.get(agent, agent) for agent in self.possible_agents}
        # Each team of agents sees with its own observation (Agent(observation=...)); those RLlib trains share their
        # policies, hence one observation.
        self.observation_spaces = {agent: self._env.observation_space(placed[agent]) for agent in self.possible_agents}
        self._critic_apart = bool(env_config.get("critic_observation_once_per_alliance", False))
        if self._critic_apart:
            if not all(any(_is_critic_key(key) for key in space.spaces) for space in self.observation_spaces.values()):
                raise ValueError("critic_observation_once_per_alliance needs the observation version 3")
        self._terrain_apart = bool(env_config.get("terrain_once_per_alliance", False))
        if self._terrain_apart and not self._critic_apart:
            raise ValueError("terrain_once_per_alliance needs critic_observation_once_per_alliance (which carries it)")
        if self._critic_apart:
            self.observation_spaces = {
                agent: spaces.Dict({key: box for key, box in space.spaces.items() if self._kept(key)})
                for agent, space in self.observation_spaces.items()
            }
        self.action_spaces = {agent: self._env.action_space(placed[agent]) for agent in self.possible_agents}
        team_spaces = list(self.observation_spaces.values())
        if any(space != team_spaces[0] for space in team_spaces):
            raise ValueError(
                "the teams of agents trained together share their policies: they need the same observation, give "
                "Agent(observation=...) only to the teams a checkpoint plays"
            )

    def _kept(self, key: str) -> bool:
        """Whether ``key`` stays in the agents' observations (not the critic's own, nor left to it)."""
        return not _is_critic_key(key) and not (self._terrain_apart and key in ALLIANCE_KEYS)

    def _for_rllib(self, values: dict) -> dict:
        """``values`` without the agents the checkpoints play."""
        return {agent: value for agent, value in values.items() if not self._checkpoint_players.plays(agent)}

    def _with_critic_keys(self, infos: dict) -> dict:
        """Each agent's infos with its alliance and the decision step (critic_group, critic_time)."""
        return {
            agent: {**information, "critic_group": self._env.allyteam_of(agent), "critic_time": self._time}
            for agent, information in infos.items()
        }

    def reset(self, *, seed=None, options=None):
        self._observations, infos = self._env.reset(seed=seed, options=options)
        self._time = 0
        observations = self._for_rllib(self._observations)
        self._playing = set(observations)
        infos = self._with_critic_keys(self._for_rllib(infos))
        return self._critic_once_per_alliance(observations, infos, set())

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
        infos = self._with_critic_keys(infos)
        # The agents ending now with their unit's death: their observation is no critic's.
        dying = {agent for agent, ended in terminations.items() if ended and agent != "__all__"} if not over else set()
        observations, infos = self._critic_once_per_alliance(observations, infos, dying)
        return observations, rewards, terminations, truncations, infos

    def _critic_once_per_alliance(self, observations: dict, infos: dict, dying: set) -> tuple[dict, dict]:
        """With critic_observation_once_per_alliance: the critic's observation in the infos of one living agent per
        alliance, out of every agent's observation."""
        if not self._critic_apart:
            return observations, infos
        given = set()
        for agent in sorted(observations):
            alliance = self._env.allyteam_of(agent)
            observation = observations[agent]
            # A living unit's: a dead unit's observation is zeros, its alliance's counts too.
            if alliance in given or agent in dying or not observation["critic_ally_alliance_counts"].any():
                continue
            infos[agent] = {
                **infos[agent],
                "critic_observation": {
                    key: value for key, value in observation.items() if _is_critic_key(key) or key in SHARED_KEYS
                },
            }
            given.add(alliance)
        stripped = {
            agent: {key: value for key, value in observation.items() if self._kept(key)}
            for agent, observation in observations.items()
        }
        return stripped, infos

    def _terminating_the_dead(self, observations, rewards, terminations, truncations, infos, over):
        """The agents whose unit died at this step terminated at once; the agents terminated before left out."""
        if not over:  # the units built since the last step; at the end, every agent is reported, the dead ones too
            self._playing = self._playing | set(observations)
        dead = self._playing - set(observations)  # died now (at the end of the episode, every agent is reported)
        by_alliance = {self._env.allyteam_of(agent): information for agent, information in infos.items()}
        # The environment's own observation of a dead unit: zeros, but its command_mask (a mask of zeros would make
        # every logit -inf, whose NaN gradients reach the weights through the masked rows of the loss).
        final = self._env.final_observations(sorted(dead)) if dead else {}
        for agent in dead:
            observations[agent] = final[agent]
            terminations[agent] = True
            # Its alliance's infos of this step (who won, counted from its side), or its own last ones.
            infos[agent] = by_alliance.get(self._env.allyteam_of(agent), {})
        playing = self._playing
        self._playing = set() if over else playing - dead
        keep = playing  # the agents RLlib still follows: those alive before this step
        return tuple({agent: value for agent, value in values.items() if agent in keep} for values in (
            observations, rewards, terminations, truncations, infos))

    def close(self):
        self._env.close()
