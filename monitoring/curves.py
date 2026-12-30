"""What this project adds to the monitoring pages (Maxalaar_Reinforcement_Learning's monitoring/curves.py, which reads
monitoring/curves.py of the repository it runs from: TensorBoard here by scripts/monitoring.py, Weights & Biases online
by scripts/synchronize.py): curve name -> function of a training iteration's result (a line
of result.json) giving a number, or None when the result has none. The part of the name before "/" is the section of
the page. Plain python: the monitoring runs it without this repository's packages."""


def _runners(result: dict) -> dict:
    return result.get("env_runners", {})


def _draw_rate(result: dict):
    victory, defeat = _runners(result).get("victory_rate"), _runners(result).get("defeat_rate")
    if isinstance(victory, (int, float)) and isinstance(defeat, (int, float)):
        return 1.0 - victory - defeat
    return None


curves = {
    # VictoryCallback, over the last 100 episodes of each env runner, seen from the first team.
    "environment/victory_rate": lambda result: _runners(result).get("victory_rate"),
    "environment/defeat_rate": lambda result: _runners(result).get("defeat_rate"),
    "environment/draw_rate": _draw_rate,
    # By the way the game started (starting armies in some games), over the last 10 episodes of each env runner.
    **{
        f"environment/{name}": lambda result, name=name: _runners(result).get(name)
        for name in (
            "game_minutes_normal_start",
            "draw_rate_normal_start",
            "game_minutes_starting_armies",
            "draw_rate_starting_armies",
            "game_minutes_twice_the_army",
            "draw_rate_twice_the_army",
            "victory_rate_twice_the_army",
        )
    },
}
