"""Centralized critic (Centralized Training, Decentralized Execution), on the observation version 3.

It sees the whole game from no unit (the environment's critic_* keys: each alliance whole, absolute positions) and
gives the value of the agents' alliance (documentation/proposed_architecture.pdf, page 3):

    Level 1  its own EntityEncoder, every entity of every list
    Level 2  AllianceSummary with learned queries: one for the ally alliance, one shared by every enemy alliance
    Level 3  [CLS | ally alliance | enemy alliance 1 .. M | context | terrain], each plus a learned role embedding,
             the empty enemy alliance slots masked; self-attention; Linear on the CLS → the value

Model configuration keys (all optional):
    critic_d                                  int   critic embedding size             (default = d_level1)
    critic_entity_projector_hidden_sizes      list  hidden layers of entity MLP       ([64])
    critic_weapon_projector_hidden_sizes      list  hidden layers of weapon MLP       ([32])
    critic_number_entity_attention_heads      int   heads at entity level             (1)
    critic_number_category_attention_heads    int   heads at the alliance lists       (1)
    critic_number_queries_per_category        int   learned queries per list          (1)
    critic_alliance_summary_hidden_sizes      list  hidden layers of the summary MLP  ([critic_d])
    critic_number_global_attention_heads      int   heads at global level             (1)
    critic_number_global_attention_layers     int   transformer layers at global level (1)
    critic_global_feedforward_size            int   feedforward dim inside layer      (128)
    critic_context_projector_hidden_sizes     list  hidden layers of context MLP      ([])
    critic_terrain_cnn_channels               list  out-channels per CNN conv layer   ([16, 32, 32])
"""

import torch
import torch.nn as nn
from maxalaar_reinforcement_learning.neural_network.create_dense_architecture import create_dense_architecture

from beyond_all_reason_reinforcement_learning.architecture.alliance_summary import (
    AllianceSummary,
    empty_slots,
    enemy_alliance_slots,
    encode_alliance_lists,
)
from beyond_all_reason_reinforcement_learning.architecture.entity_encoder import EntityEncoder
from beyond_all_reason_reinforcement_learning.architecture.terrain_encoder import TerrainEncoder

# Level 3 roles of the critic's tokens.
CLS, ALLY_ALLIANCE, ENEMY_ALLIANCE, CONTEXT, TERRAIN = range(5)


class CentralizedCritic(nn.Module):
    def __init__(self, observation_space, model_config: dict, activation_function_class=nn.ReLU):
        super().__init__()
        spaces = observation_space.spaces
        config = model_config
        d = config.get("critic_d", config.get("d_level1", 64))
        self.d = d
        self.number_of_enemy_alliances = enemy_alliance_slots(spaces, "critic")
        queries = config.get("critic_number_queries_per_category", 1)
        terrain_height, terrain_width = spaces["terrain"].shape[:2]

        self.entity_encoder = EntityEncoder(
            n_chassis=spaces["critic_ally_alliance_units_chassis"].shape[-1],
            n_state=spaces["critic_ally_alliance_units_state"].shape[-1],  # no features relative to a unit
            n_weapon=spaces["critic_ally_alliance_units_weapons"].shape[-1],
            d_level1=d,
            entity_projector_hidden_sizes=config.get("critic_entity_projector_hidden_sizes", [64]),
            weapon_projector_hidden_sizes=config.get("critic_weapon_projector_hidden_sizes", [32]),
            number_entity_attention_heads=config.get("critic_number_entity_attention_heads", 1),
            activation_function_class=activation_function_class,
        )
        summary = dict(
            d_level1=d,
            d_level2=d,
            d_output=d,
            number_queries=queries,
            number_category_attention_heads=config.get("critic_number_category_attention_heads", 1),
            hidden_sizes=config.get("critic_alliance_summary_hidden_sizes", [d]),
            activation_function_class=activation_function_class,
            learned_queries=True,
        )
        self.ally_alliance_summary = AllianceSummary(**summary)
        self.enemy_alliance_summary = AllianceSummary(**summary)  # shared by every enemy alliance
        self.context_projector = create_dense_architecture(
            input_dimension=spaces["context"].shape[0],
            configuration_hidden_layers=config.get("critic_context_projector_hidden_sizes", []),
            output_dimension=d,
            activation_function_class=activation_function_class,
        )
        self.terrain_encoder = TerrainEncoder(
            terrain_height=terrain_height,
            terrain_width=terrain_width,
            d_level3=d,
            cnn_channels=config.get("critic_terrain_cnn_channels", [16, 32, 32]),
            activation_function_class=activation_function_class,
        )
        self.cls_token = nn.Parameter(torch.randn(d))
        self.role_embeddings = nn.Parameter(torch.randn(5, d) * 0.02)
        number_heads = config.get("critic_number_global_attention_heads", 1)
        assert d % number_heads == 0, f"critic_d ({d}) must be divisible by critic_number_global_attention_heads"
        self.global_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d,
                nhead=number_heads,
                dim_feedforward=config.get("critic_global_feedforward_size", 128),
                dropout=0.0,
                batch_first=True,
            ),
            num_layers=config.get("critic_number_global_attention_layers", 1),
            enable_nested_tensor=False,  # the padding mask with nested tensors does not export
        )
        self.value_head = nn.Linear(d, 1)

    def forward(self, observation: dict[str, torch.Tensor]) -> torch.Tensor:  # (B,): the ally alliance's value
        device = self.cls_token.device
        observation = {key: value.to(device).float() for key, value in observation.items()}
        B = observation["context"].shape[0]

        ally = encode_alliance_lists(self.entity_encoder, observation, "critic_ally_alliance", self.d)
        tokens = [self.cls_token.expand(B, -1), self.ally_alliance_summary(*ally)]
        roles = [CLS, ALLY_ALLIANCE]
        padding = [torch.zeros(B, dtype=torch.bool, device=device)] * 2
        for m in range(1, self.number_of_enemy_alliances + 1):
            enemy = encode_alliance_lists(self.entity_encoder, observation, f"critic_enemy_alliance_{m}", self.d)
            tokens.append(self.enemy_alliance_summary(*enemy))
            roles.append(ENEMY_ALLIANCE)
            padding.append(empty_slots(enemy[-1]))
        tokens += [self.context_projector(observation["context"]), self.terrain_encoder(observation["terrain"])]
        roles += [CONTEXT, TERRAIN]
        padding += [torch.zeros(B, dtype=torch.bool, device=device)] * 2

        sequence = torch.stack(tokens, dim=1) + self.role_embeddings[roles]  # (B, M + 4, d)
        attended = self.global_transformer(sequence, src_key_padding_mask=torch.stack(padding, dim=1))
        return self.value_head(attended[:, 0]).squeeze(-1)
