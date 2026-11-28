"""Level 2: one alliance → one token (documentation/proposed_architecture.pdf, page 2).

An alliance has two entity lists, its units and its buildings, each summed up by its own attention (K queries each),
and the counts of its entities (log(1 + n) of its units, buildings and vital units, taken by the environment before
the lists are truncated: the attention is a weighted mean, the same for 1 or 100 identical entities).
MLP(unit tokens ∥ building tokens ∥ counts) makes the alliance token.

The actor has two: one for its own alliance, one shared by every enemy alliance (no enemy alliance has a role of its
own, and one network plays any number of them); the critic its own two.
"""

import torch
import torch.nn as nn
from maxalaar_reinforcement_learning.neural_network.create_dense_architecture import create_dense_architecture

from beyond_all_reason_reinforcement_learning.architecture.category_aggregation import CategoryAggregation

NUMBER_OF_COUNTS = 3  # beyond_all_reason_environment's COUNT_FEATURES


class AllianceSummary(nn.Module):
    def __init__(
        self,
        d_level1: int,
        d_level2: int,
        d_output: int,
        number_queries: int,
        number_category_attention_heads: int,
        hidden_sizes: list[int],
        activation_function_class=nn.ReLU,
        learned_queries: bool = False,
    ):
        """``learned_queries``: the queries are learned (the critic), not given by the caller (the actor)."""
        super().__init__()
        learned = number_queries if learned_queries else 0
        self.units = CategoryAggregation(d_level1, d_level2, number_category_attention_heads, learned)
        self.buildings = CategoryAggregation(d_level1, d_level2, number_category_attention_heads, learned)
        self.merge = create_dense_architecture(
            input_dimension=2 * number_queries * d_level2 + NUMBER_OF_COUNTS,
            configuration_hidden_layers=hidden_sizes,
            output_dimension=d_output,
            activation_function_class=activation_function_class,
        )

    def forward(
        self,
        unit_tokens: torch.Tensor,  # (B, N_units, d_level1)
        unit_mask: torch.Tensor,  # (B, N_units)
        building_tokens: torch.Tensor,  # (B, N_buildings, d_level1)
        building_mask: torch.Tensor,  # (B, N_buildings)
        counts: torch.Tensor,  # (B, 3)
        unit_queries: torch.Tensor | None = None,  # (B, K, d_level2), None for learned queries
        building_queries: torch.Tensor | None = None,
    ) -> torch.Tensor:  # (B, d_output)
        units = self.units(unit_tokens, unit_mask, unit_queries).flatten(1)  # (B, K·d_level2)
        buildings = self.buildings(building_tokens, building_mask, building_queries).flatten(1)
        return self.merge(torch.cat([units, buildings, counts], dim=-1))


def enemy_alliance_slots(observation_space_keys, prefix: str) -> int:
    """M, the enemy alliance slots of the observation: <prefix>_enemy_alliance_<m>_counts for m = 1 .. M."""
    return sum(1 for key in observation_space_keys if key.startswith(f"{prefix}_enemy_alliance_") and key.endswith("_counts"))


def encode_alliance_lists(
    entity_encoder: nn.Module, observation: dict[str, torch.Tensor], group: str, d_level1: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A group's two lists through Level 1, and its counts: (unit tokens, unit mask, building tokens, building mask,
    counts), as AllianceSummary takes them. ``observation``: tensors on the module's device."""
    encoded = []
    for kind, mask_name in (("units", "unit_mask"), ("buildings", "building_mask")):
        chassis = observation[f"{group}_{kind}_chassis"]  # (B, N, n_chassis)
        B, N = chassis.shape[:2]
        state = observation[f"{group}_{kind}_state"]
        weapons = observation[f"{group}_{kind}_weapons"]  # (B, N, W, n_weapon)
        weapon_mask = observation[f"{group}_{kind}_weapon_mask"]
        # Explicit last-dimension sizes: reshape(0, -1) is ambiguous when N = 0.
        tokens = entity_encoder(
            chassis.reshape(B * N, chassis.shape[-1]),
            state.reshape(B * N, state.shape[-1]),
            weapons.reshape(B * N, weapons.shape[-2], weapons.shape[-1]),
            weapon_mask.reshape(B * N, weapon_mask.shape[-1]),
        ).reshape(B, N, d_level1)
        encoded += [tokens, observation[f"{group}_{mask_name}"]]
    return (*encoded, observation[f"{group}_counts"])


def empty_slots(counts: torch.Tensor) -> torch.Tensor:
    """(B,) True where an alliance slot holds no entity (no alliance there): masked at Level 3."""
    return counts[:, :2].sum(dim=-1) == 0.0
