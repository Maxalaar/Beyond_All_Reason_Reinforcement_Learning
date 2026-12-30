from collections import defaultdict, deque

from beyond_all_reason_environment.start_script import FRAMES_PER_SECOND
from ray.rllib.algorithms.callbacks import DefaultCallbacks

# Episodes the rates are averaged over, on each environment runner.
WINDOW = 100
# And those by the way the game started: fewer, a training of long games plays ~4 of them per update and environment runner.
START_WINDOW = 10
# A starting army so much larger than the enemy's that the game should be finished: at least this many units, and twice the
# enemy's (the measure of the slow ends of version_6, 2026-12-29).
LARGE_ARMY = 20


class VictoryCallback(DefaultCallbacks):
    """Victory and defeat rates of the agents' alliance over the last WINDOW episodes of each environment runner
    (env_runners/victory_rate, env_runners/defeat_rate; RLlib then averages the runners).

    The episode return does not give them in self-play, where it sums the agents of both sides. The latest
    information of the episode tells who lost (beyond_all_reason_environment: allies_defeated, enemies_defeated; a
    side can lose with units left when the scenario ends the game with its commander); neither or both: a draw.

    Also the victory rate against each number of opponents at the start of the episode
    (env_runners/victory_rate_against_<number>), over the last WINDOW episodes with that number: it shows where the
    agents stand when that number is drawn for each episode (TeamConfiguration.units given as (minimum, maximum)).

    With starting armies in some games (the scenario's StartingArmies, the infos of the reset: starting_armies), by the
    way the game started, over the last START_WINDOW episodes of each: draw_rate_<start> and game_minutes_<start>, for
    normal_start, starting_armies, and among them twice_the_army (a side with LARGE_ARMY units and twice the enemy's),
    with victory_rate_twice_the_army, the larger side's. The number of opponents counts for the normal starts only.

    The windows are kept here: RLlib's own window (log_value(window=...)) restarts at every training iteration, so a
    stopping criterion on it would judge ~40 episodes only.

    Stopping criteria go on env_runners/victory_rate_full_window: the victory rate once WINDOW episodes are seen, 0
    before. On victory_rate, a lucky start stopped trainings after ~15 episodes (5 per environment runner); Tune's
    stopping dictionary stops when any of its keys is reached, so it cannot also ask for a number of episodes.
    """

    def __init__(self):
        super().__init__()
        # (victory, defeat) of the last episodes of this environment runner: the callback lives as long as it.
        self._outcomes: deque[tuple[float, float]] = deque(maxlen=WINDOW)
        # Victories of the last episodes, by number of opponents at the start.
        self._victories_against: defaultdict[int, deque[float]] = defaultdict(lambda: deque(maxlen=WINDOW))
        # The opponents at the start of the episodes being played, by episode id.
        self._opponents: dict[str, int] = {}
        # Their starting armies (allies, enemies), by episode id; none for a normal start.
        self._armies: dict[str, tuple[int, int]] = {}
        # By start: (draw, minutes, victory of the larger side) of the last episodes.
        self._by_start: defaultdict[str, deque] = defaultdict(lambda: deque(maxlen=START_WINDOW))

    def on_episode_start(self, *, episode, **kwargs) -> None:
        # Counted here: with "truncate_episodes", the episode given at its end is only its last piece, whose first
        # information is from the middle of the game (a curve per number of enemies left, 2026-12-22).
        for agent_episode in episode.agent_episodes.values():
            information = agent_episode.get_infos(-1)
            if information.get("starting_armies") is not None:
                self._armies[episode.id_] = information["starting_armies"]
                return
            if information.get("enemies_alive") is not None:
                self._opponents[episode.id_] = information["enemies_alive"]
                return

    def on_episode_end(self, *, episode, metrics_logger=None, **kwargs) -> None:
        opponents = self._opponents.pop(episode.id_, None)
        armies = self._armies.pop(episode.id_, None)
        informations = [
            agent_episode.get_infos(-1)
            for agent_episode in episode.agent_episodes.values()
            if len(agent_episode.infos) > 0
        ]
        if not informations or metrics_logger is None:
            return
        last = max(informations, key=lambda information: information.get("episode_frame", 0))
        allies_defeated, enemies_defeated = bool(last["allies_defeated"]), bool(last["enemies_defeated"])
        victory = float(enemies_defeated and not allies_defeated)
        self._outcomes.append((victory, float(allies_defeated and not enemies_defeated)))
        if opponents is not None:
            victories = self._victories_against[opponents]
            victories.append(victory)
            metrics_logger.log_value(
                f"victory_rate_against_{opponents}", sum(victories) / len(victories), reduce="mean", window=1
            )

        self._log_start(metrics_logger, armies, victory, self._outcomes[-1][1], last.get("episode_frame", 0))

        # window=1: the iteration reports the rates after its last episode.
        metrics_logger.log_value(
            "victory_rate", sum(v for v, _ in self._outcomes) / len(self._outcomes), reduce="mean", window=1
        )
        metrics_logger.log_value(
            "defeat_rate", sum(d for _, d in self._outcomes) / len(self._outcomes), reduce="mean", window=1
        )
        metrics_logger.log_value("victory_rate_episodes", len(self._outcomes), reduce="mean", window=1)
        full_window = len(self._outcomes) == WINDOW
        metrics_logger.log_value(
            "victory_rate_full_window",
            sum(v for v, _ in self._outcomes) / WINDOW if full_window else 0.0,
            reduce="mean",
            window=1,
        )

    def _log_start(self, metrics_logger, armies: tuple[int, int] | None, victory: float, defeat: float, frame: int) -> None:
        """The curves by the way the game started."""
        starts = ["normal_start"] if armies is None else ["starting_armies"]
        larger_wins = 0.0
        if armies is not None and max(armies) >= LARGE_ARMY and max(armies) >= 2 * min(armies):
            starts.append("twice_the_army")
            larger_wins = victory if armies[0] > armies[1] else defeat
        for start in starts:
            games = self._by_start[start]
            games.append((1.0 - victory - defeat, frame / FRAMES_PER_SECOND / 60, larger_wins))
            draws, minutes, victories = (sum(values) / len(games) for values in zip(*games))
            metrics_logger.log_value(f"draw_rate_{start}", draws, reduce="mean", window=1)
            metrics_logger.log_value(f"game_minutes_{start}", minutes, reduce="mean", window=1)
            if start == "twice_the_army":
                metrics_logger.log_value(f"victory_rate_{start}", victories, reduce="mean", window=1)
