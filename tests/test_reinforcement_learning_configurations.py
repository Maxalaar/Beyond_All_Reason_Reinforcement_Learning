"""The training configurations of configurations/ load (no engine, no training)."""

from pathlib import Path

import pytest

pytest.importorskip("maxalaar_reinforcement_learning")

from maxalaar_reinforcement_learning.configuration.curriculum_configuration import CurriculumConfiguration  # noqa: E402
from maxalaar_reinforcement_learning.configuration.experimentation_configuration import (  # noqa: E402
    ExperimentationConfiguration,
)
from maxalaar_reinforcement_learning.training.build_algorithm_configuration import (  # noqa: E402
    build_algorithm_configuration,
)
from maxalaar_reinforcement_learning.training.curriculum_training import check_stages  # noqa: E402
from maxalaar_reinforcement_learning.utilities.save.get_configuration_class import get_configuration_class  # noqa: E402

CONFIGURATIONS = Path(__file__).resolve().parents[1] / "configurations"
# Not a training: the Beyond All Reason curves of the monitoring page.
MONITORING_CURVES = CONFIGURATIONS / "monitoring_curves.py"


@pytest.mark.parametrize(
    "path",
    sorted(set(CONFIGURATIONS.glob("*.py")) - {MONITORING_CURVES}) + sorted((CONFIGURATIONS / "legacy").glob("*.py")),
    ids=lambda path: path.stem,
)
def test_configurations_load(path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(CONFIGURATIONS.parent)  # stage paths of a curriculum are relative to the repository root
    configuration = get_configuration_class(str(path))
    if isinstance(configuration, CurriculumConfiguration):
        check_stages(configuration, [get_configuration_class(str(stage)) for stage in configuration.stages])
    else:
        assert isinstance(configuration, ExperimentationConfiguration)
        build_algorithm_configuration(configuration)[1].validate()
        reinforcement_learning = configuration.reinforcement_learning_configuration
        if configuration.environment_configuration.get("terminate_dead_agents"):
            # A dead unit ends at once: only the critic per alliance gives it what follows its death.
            assert reinforcement_learning.group_critic
        else:
            # Cut by a batch, a dead unit would lose the team's outcome (MultiAgentEpisode.cut drops waiting actions).
            assert reinforcement_learning.batch_mode == "complete_episodes"
        # Checkpoint plays a checkpoint from its exported policy.
        assert configuration.reinforcement_learning_configuration.export_policies_at_checkpoint


def test_the_monitoring_curves_read_a_result():
    namespace: dict = {}
    exec(MONITORING_CURVES.read_text(), namespace)
    curves = namespace["monitoring_curves"]
    result = {"env_runners": {"victory_rate": 0.5, "defeat_rate": 0.4}}
    assert {name: function(result) for name, function in curves.items()} == pytest.approx(
        {"beyond_all_reason/victory_rate": 0.5, "beyond_all_reason/defeat_rate": 0.4, "beyond_all_reason/draw_rate": 0.1}
    )
    assert curves["beyond_all_reason/draw_rate"]({}) is None
