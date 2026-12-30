"""Victory and defeat rates of VictoryCallback, on episodes written by hand (no engine)."""

import pytest

pytest.importorskip("ray")

from ray.rllib.env.multi_agent_episode import MultiAgentEpisode  # noqa: E402
from ray.rllib.utils.metrics.metrics_logger import MetricsLogger  # noqa: E402

from beyond_all_reason_reinforcement_learning.victory_callback import WINDOW, VictoryCallback  # noqa: E402


def information(frame: int, allies_alive: int, enemies_alive: int) -> dict:
    return {
        "episode_frame": frame,
        "allies_alive": allies_alive,
        "enemies_alive": enemies_alive,
        "allies_defeated": allies_alive == 0,
        "enemies_defeated": enemies_alive == 0,
    }


def two_agent_episode(
    final_allies_alive: int, final_enemies_alive: int, callback: VictoryCallback | None = None, cut: bool = False
) -> MultiAgentEpisode:
    """Agent a dies at frame 32; b lives on to frame 64, where the episode ends with these counts. The callback sees
    the start; cut: only the last piece of the episode is returned, as with "truncate_episodes"."""
    episode = MultiAgentEpisode()
    episode.add_env_reset(observations={"a": 0, "b": 0}, infos={"a": information(0, 2, 2), "b": information(0, 2, 2)})
    if callback is not None:
        callback.on_episode_start(episode=episode)
    episode.add_env_step(
        observations={"a": 1, "b": 1},
        actions={"a": 0, "b": 0},
        rewards={"a": 0, "b": 0},
        infos={"a": information(32, 1, 1), "b": information(32, 1, 1)},
        terminateds={"a": True},
        truncateds={},
    )
    if cut:
        episode = episode.cut()
    episode.add_env_step(
        observations={"b": 2},
        actions={"b": 0},
        rewards={"b": 0},
        infos={"b": information(64, final_allies_alive, final_enemies_alive)},
        terminateds={"b": True, "__all__": True},
        truncateds={},
    )
    return episode


def rates(callback: VictoryCallback, episodes: list) -> tuple[float, float]:
    logger = MetricsLogger()
    for episode in episodes:
        callback.on_episode_end(episode=episode, metrics_logger=logger, env_index=0)
    return logger.peek("victory_rate"), logger.peek("defeat_rate")


def test_the_latest_information_decides_victory_defeat_or_draw():
    assert rates(VictoryCallback(), [two_agent_episode(1, 0)]) == (1.0, 0.0)  # a died, b won
    assert rates(VictoryCallback(), [two_agent_episode(0, 1)]) == (0.0, 1.0)
    assert rates(VictoryCallback(), [two_agent_episode(1, 1)]) == (0.0, 0.0)  # time limit


def test_the_rates_cover_the_last_episodes_across_iterations():
    callback = VictoryCallback()
    rates(callback, [two_agent_episode(1, 0)] * 30)  # an earlier iteration: 30 victories
    # The next iteration (a new logger, as RLlib's per iteration) still counts them.
    assert rates(callback, [two_agent_episode(1, 1)] * 10) == (30 / 40, 0.0)
    # Only the last WINDOW episodes count.
    assert rates(callback, [two_agent_episode(1, 1)] * WINDOW) == (0.0, 0.0)


@pytest.mark.parametrize("cut", [False, True])
def test_the_victory_rate_is_also_kept_by_number_of_opponents(cut):
    # two_agent_episode starts against 2 enemies (enemies_alive at frame 0).
    callback = VictoryCallback()
    logger = MetricsLogger()
    for counts in [(1, 0), (1, 0), (0, 1), (1, 1)]:
        episode = two_agent_episode(*counts, callback=callback, cut=cut)
        callback.on_episode_end(episode=episode, metrics_logger=logger, env_index=0)
    assert logger.peek("victory_rate_against_2") == 2 / 4
    assert logger.peek("victory_rate") == 2 / 4
    assert not callback._opponents
    # No curve for the enemies left where the episode was cut.
    assert set(callback._victories_against) == {2}


def test_the_stopping_rate_waits_for_a_full_window():
    callback = VictoryCallback()
    logger = MetricsLogger()
    for episode in [two_agent_episode(1, 0)] * (WINDOW - 1):
        callback.on_episode_end(episode=episode, metrics_logger=logger, env_index=0)
    assert logger.peek("victory_rate") == 1.0
    assert logger.peek("victory_rate_full_window") == 0.0  # a lucky start does not stop the training
    callback.on_episode_end(episode=two_agent_episode(0, 1), metrics_logger=logger, env_index=0)
    assert logger.peek("victory_rate_full_window") == (WINDOW - 1) / WINDOW


def test_a_side_that_lost_its_commander_lost_with_units_left():
    # Two enemies still alive, but the environment says they lost (scenario.commander_death_ends_game).
    episode = two_agent_episode(1, 2)
    final_information = {"episode_frame": 64, "allies_alive": 1, "enemies_alive": 2}
    episode.agent_episodes["b"].infos[-1] = {**final_information, "allies_defeated": False, "enemies_defeated": True}
    assert rates(VictoryCallback(), [episode]) == (1.0, 0.0)


def test_the_games_are_also_told_apart_by_their_start():
    callback = VictoryCallback()
    logger = MetricsLogger()
    # (armies of the reset, last counts): a normal start, balanced armies, then the larger one wins, loses, draws.
    for armies, counts in [(None, (1, 0)), ((20, 15), (1, 1)), ((40, 5), (1, 0)), ((5, 40), (1, 0)), ((40, 5), (1, 1))]:
        episode = two_agent_episode(*counts)
        if armies is not None:
            callback._armies[episode.id_] = armies
        else:
            callback._opponents[episode.id_] = 2
        callback.on_episode_end(episode=episode, metrics_logger=logger, env_index=0)
    assert logger.peek("draw_rate_normal_start") == 0.0
    assert logger.peek("draw_rate_starting_armies") == 2 / 4
    assert logger.peek("draw_rate_twice_the_army") == pytest.approx(1 / 3)
    assert logger.peek("victory_rate_twice_the_army") == pytest.approx(1 / 3)
    assert logger.peek("game_minutes_twice_the_army") == pytest.approx(64 / 30 / 60)
    # Not one curve per number of enemies drawn.
    assert set(callback._victories_against) == {2}
    assert not callback._armies


def test_the_starting_armies_are_read_at_the_start_of_the_episode():
    callback = VictoryCallback()
    episode = MultiAgentEpisode()
    episode.add_env_reset(observations={"a": 0}, infos={"a": {**information(0, 2, 2), "starting_armies": (3, 1)}})
    callback.on_episode_start(episode=episode)
    assert callback._armies == {episode.id_: (3, 1)} and not callback._opponents
