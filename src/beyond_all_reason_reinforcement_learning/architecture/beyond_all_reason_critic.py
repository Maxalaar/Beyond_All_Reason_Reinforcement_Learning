"""The one critic of several policies (policies.py: the commander's and the units'), a module of its own: the
CentralizedCritic that a BeyondAllReasonModule holds, under the same names, so that it starts from its weights.

configuration.group_critic_architecture (the library's group_critic/critic_module.py); its observation space:
ray_multi_agent_environment.critic_observation_space; its model configuration: the critic_* keys of centralized_critic.py.
"""

from typing import Any

import torch
import torch.nn as nn
from maxalaar_reinforcement_learning.group_critic.critic_module import GroupCriticModule
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis import ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.utils.annotations import override

from beyond_all_reason_reinforcement_learning.architecture.beyond_all_reason_module import (
    use_exact_attention,
    widened_context,
)
from beyond_all_reason_reinforcement_learning.architecture.centralized_critic import CentralizedCritic


class BeyondAllReasonCritic(GroupCriticModule):
    @override(TorchRLModule)
    def setup(self) -> None:
        activation_class = self.model_config.get("activation_function_class", nn.ReLU)
        self.centralized_critic = CentralizedCritic(self.observation_space, self.model_config, activation_class)
        use_exact_attention()
        self.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    @override(TorchRLModule)
    def set_state(self, state: dict[str, Any]) -> None:
        """Its own weights, or those of a BeyondAllReasonModule with its critic, whose policy is left out."""
        own = self.state_dict()
        if missing := own.keys() - state.keys():
            # RLlib would say nothing, and the training start from a critic drawn at random.
            raise ValueError(f"no critic in these weights: {sorted(missing)[:3]}... missing")
        super().set_state(widened_context({name: value for name, value in state.items() if name in own}, own))

    @override(ValueFunctionAPI)
    def compute_values(self, batch: dict[str, Any], embeddings: Any | None = None) -> torch.Tensor:
        return self.centralized_critic(batch[Columns.OBS])  # (B,): the value of each alliance and time step
