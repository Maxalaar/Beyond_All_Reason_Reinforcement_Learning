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


@pytest.mark.parametrize("path", sorted(CONFIGURATIONS.glob("*.py")), ids=lambda path: path.stem)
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
