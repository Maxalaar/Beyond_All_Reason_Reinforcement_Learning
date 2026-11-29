"""What this project adds to the monitoring page (Maxalaar_Reinforcement_Learning's scripts/monitoring.py, which reads
monitoring/curves.py of the repository it runs from): curve name -> function of a training iteration's result (a line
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
    "beyond_all_reason/victory_rate": lambda result: _runners(result).get("victory_rate"),
    "beyond_all_reason/defeat_rate": lambda result: _runners(result).get("defeat_rate"),
    "beyond_all_reason/draw_rate": _draw_rate,
}
