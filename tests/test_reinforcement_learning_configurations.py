"""The training configurations of configurations/ load (no engine, no training)."""

import socket
from pathlib import Path

import pytest

pytest.importorskip("maxalaar_reinforcement_learning")

from maxalaar_reinforcement_learning.configuration.experimentation_configuration import (  # noqa: E402
    ExperimentationConfiguration,
)
from maxalaar_reinforcement_learning.training.build_algorithm_configuration import (  # noqa: E402
    build_algorithm_configuration,
)
from maxalaar_reinforcement_learning.utilities.save.get_configuration_class import get_configuration_class  # noqa: E402

CONFIGURATIONS = Path(__file__).resolve().parents[1] / "configurations"
# What this project adds to the monitoring pages (Maxalaar_Reinforcement_Learning's monitoring/curves.py).
MONITORING_CURVES = CONFIGURATIONS.parent / "monitoring" / "curves.py"


# What a training starts from in a checkpoint: Hugging Face shares only the exported policies.
MODULE = Path("learner_group") / "learner" / "rl_module"


def _machine(checkpoint: Path) -> str:
    """Whose training it is: experiments/<machine>/..."""
    parts = Path(checkpoint).parts
    assert parts[0] == "experiments", checkpoint
    return parts[1]


@pytest.mark.parametrize("path", sorted(CONFIGURATIONS.glob("*.py")), ids=lambda path: path.stem)
def test_configurations_load(path: Path, tmp_path: Path):
    configuration = get_configuration_class(str(path))
    assert isinstance(configuration, ExperimentationConfiguration)
    reinforcement_learning = configuration.reinforcement_learning_configuration
    start = reinforcement_learning.initialization_checkpoint_path
    if start is not None and not (Path(start) / MODULE).exists() and _machine(start) != socket.gethostname().lower():
        # A training's checkpoints stay whole only on the machine that made them: checked without it here.
        reinforcement_learning.initialization_checkpoint_path = None
    build_algorithm_configuration(configuration, tmp_path)[1].validate()
    if configuration.environment_configuration.get("terminate_dead_agents"):
        # A dead unit ends at once: only the critic per alliance gives it what follows its death.
        assert reinforcement_learning.group_critic
    else:
        # Cut by a batch, a dead unit would lose the team's outcome (MultiAgentEpisode.cut drops waiting actions).
        assert reinforcement_learning.batch_mode == "complete_episodes"
    # Checkpoint plays a checkpoint from its exported policy.
    assert reinforcement_learning.export_policies_at_checkpoint


def test_the_monitoring_curves_read_a_result():
    namespace: dict = {}
    exec(MONITORING_CURVES.read_text(), namespace)
    curves = namespace["curves"]
    result = {"env_runners": {"victory_rate": 0.5, "defeat_rate": 0.4}}
    assert {name: function(result) for name, function in curves.items()} == pytest.approx(
        {"environment/victory_rate": 0.5, "environment/defeat_rate": 0.4, "environment/draw_rate": 0.1}
    )
    assert curves["environment/draw_rate"]({}) is None
