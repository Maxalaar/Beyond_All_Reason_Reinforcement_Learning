"""Who plays which policy when the commander has its own (the user's choice, 2026-12-27): the commander's and the one of
every other unit, trained together with one critic (BeyondAllReasonCritic).

The commander is unlike the others: its death ends the game. With one policy for all, it went and fought as they did.

A commander is known by its agent's name, "team<t>_unit_<k>", the same in every game: the units placed at the start take
the first numbers, in the order of the scenario, and no factory builds a commander.
"""

from collections.abc import Callable

from beyond_all_reason_environment.units import COMMANDERS

COMMANDER_POLICY = "commander_policy"
UNIT_POLICY = "unit_policy"
ROLE_POLICIES = {COMMANDER_POLICY, UNIT_POLICY}


def _placed_units(team) -> list[str]:
    """The name in the game of each unit placed of a team of a scenario, in the order of its agents."""
    counts = (team.units or {}).items()
    if any(not isinstance(count, int) for _, count in counts):
        raise ValueError("policies per role need fixed numbers of units placed: an agent's name says its unit")
    return [name for name, count in counts for _ in range(count)]


def commander_agents(scenario) -> set[str]:
    """The agents that are commanders."""
    return {
        f"team{index}_unit_{rank}"
        for index, team in enumerate(scenario.teams)
        if set(team.units or {}) & COMMANDERS
        for rank, name in enumerate(_placed_units(team))
        if name in COMMANDERS
    }


def first_built_agents(environment) -> dict[str, str]:
    """The first agent that a factory gives to each team of agents with factories of a ReinforcementLearningEnvironment
    -> an agent placed of its team."""
    first = {}
    for team, configuration in enumerate(environment.configuration.game.scenario.teams):
        placed = [agent for agent in environment.possible_agents if agent.startswith(f"team{team}_")]
        if configuration.factories and placed:
            first[f"team{team}_unit_{len(placed)}"] = placed[0]
    return first


def policy_mapping(scenario) -> Callable:
    """configuration.policy_mapping_function: each agent's policy, by its role in ``scenario``."""
    commanders = frozenset(commander_agents(scenario))

    def policy_of(agent_id, episode=None, **kwargs) -> str:
        return COMMANDER_POLICY if agent_id in commanders else UNIT_POLICY

    return policy_of
