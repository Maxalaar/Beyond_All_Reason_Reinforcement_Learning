"""Hierarchical attention RLModule for Beyond All Reason combat scenarios, on the observation version 3
(documentation/proposed_architecture.pdf). Policies trained on versions 1 and 2 play from their exported ONNX.

Actor (one unit's decision):

    Level 1  EntityEncoder (shared weights for every entity):
        chassis ∥ state → MLP → entity_query; weapon[i] → MLP → weapon_token; cross-attention → weapon_context;
        Linear(entity_query ∥ weapon_context) → entity_token (d_level1). The unit itself → t_self.

    Level 2  AllianceSummary, one token per alliance:
        K queries per list made from t_self (4 MLPs: ally units, ally buildings, enemy units, enemy buildings, the
        enemy ones shared by every enemy alliance); an attention over the units, one over the buildings;
        MLP(unit tokens ∥ building tokens ∥ counts) → the alliance token (d_level3). One summary for the ally
        alliance, one shared by every enemy alliance.

    Level 3  [t_self | ally alliance | enemy alliance 1 .. M | context | terrain]: M + 4 tokens, each plus a learned
        role embedding (self, ally alliance, enemy alliance, context, terrain), the empty enemy alliance slots
        masked; self-attention; the token at position 0 → embedding (d_level3) → action heads.

    Action heads:
        command  logits, masked by command_mask → Categorical
        target   (μ_x, μ_z, log_σ_x, log_σ_z) → Gaussian squashed into the target space (a point of the map): every
                 draw is a real map point, see _BoundedTarget

Centralized critic: CentralizedCritic (its own weights, from no unit; centralized_critic.py).

Actor model configuration keys (all optional — defaults match a small network):
    d_level1                        int   entity token size                     (64)
    d_level2                        int   list token size                       (= d_level1)
    d_level3                        int   alliance and global token size        (= d_level1)
    entity_projector_hidden_sizes   list  hidden layers of chassis+state MLP    ([64])
    weapon_projector_hidden_sizes   list  hidden layers of weapon MLP           ([32])
    number_entity_attention_heads   int   attention heads at Level 1            (1)
    number_category_attention_heads int   attention heads over a list           (1)
    number_queries_per_category     int   K, queries per list                   (1)
    category_query_hidden_sizes     list  hidden layers of the MLP t_self → queries ([d_level1])
    alliance_summary_hidden_sizes   list  hidden layers of the summary MLP      ([d_level3])
    number_global_attention_heads   int   attention heads at Level 3            (1)
    number_global_attention_layers  int   transformer layers at Level 3         (1)
    global_feedforward_size         int   feedforward dim inside Level 3 layer  (128)
    context_projector_hidden_sizes  list  hidden layers of context MLP          ([])
    terrain_cnn_channels            list  out-channels per conv layer           ([16, 32, 32])
    action_hidden_sizes             list  hidden layers of action MLP head      ([64, 32])
    activation_function_class       type  PyTorch activation class              (nn.ReLU)
    critic_observation_space        Dict  the critic's observation, when the agents' has not its keys
                                          (ray_multi_agent_environment.critic_observation_space)
The critic's: centralized_critic.py.
"""

import math
from typing import Any

import numpy as np
import ray
import torch
import torch.nn as nn
import tree
from maxalaar_reinforcement_learning.neural_network.create_dense_architecture import create_dense_architecture
from maxalaar_reinforcement_learning.training.is_env_runner_process import is_env_runner_process
from ray.rllib.core.columns import Columns
from ray.rllib.core.distribution.torch.torch_distribution import (
    TorchCategorical,
    TorchDeterministic,
    TorchMultiDistribution,
    TorchSquashedGaussian,
)
from ray.rllib.core.learner.utils import make_target_network
from ray.rllib.core.rl_module.apis import (
    TARGET_NETWORK_ACTION_DIST_INPUTS,
    InferenceOnlyAPI,
    TargetNetworkAPI,
    ValueFunctionAPI,
)
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.models.torch.torch_distributions import TorchDistribution
from ray.rllib.utils.annotations import override

from beyond_all_reason_reinforcement_learning.architecture.alliance_summary import (
    AllianceSummary,
    empty_slots,
    enemy_alliance_slots,
    encode_alliance_lists,
)
from beyond_all_reason_reinforcement_learning.architecture.centralized_critic import CentralizedCritic
from beyond_all_reason_reinforcement_learning.architecture.entity_encoder import EntityEncoder
from beyond_all_reason_reinforcement_learning.architecture.terrain_encoder import TerrainEncoder

# Level 3 roles of the actor's tokens.
SELF, ALLY_ALLIANCE, ENEMY_ALLIANCE, CONTEXT, TERRAIN = range(5)
# The query MLPs made from t_self: one per list kind; the enemy ones serve every enemy alliance.
QUERY_LISTS = ("ally_units", "ally_buildings", "enemy_units", "enemy_buildings")


# Draws of the target's Gaussian that estimate the entropy of its squashed distribution, for each sample.
_ENTROPY_DRAWS = 8


class _PerSampleDeterministic(TorchDeterministic):
    """A deterministic action has log-probability 0, one value per sample. RLlib's TorchDeterministic keeps the
    action dimensions ((B, 2) for the target), which TorchMultiDistribution.logp cannot add to the command's (B,)."""

    def logp(self, value: torch.Tensor, **kwargs) -> torch.Tensor:
        return torch.zeros(self.loc.shape[:1], device=self.loc.device)


class _BoundedTarget(TorchSquashedGaussian):
    """The target point: a Gaussian squashed by tanh into [low, high] (the map), so that every draw is a map point.

    With RLlib's default for a Box space, a Gaussian whose draws the environment clipped to the map, the policy of
    combined_arms_attack_nearest_ppo drifted to a mean of (-4.4, -4.3) and a standard deviation of ~5 (97 % of the draws
    off the map, clipped to its corner (0, 0)): once off the map, a wider distribution no longer changed the action
    played, so nothing held its spread, and the entropy grew with it.

    RLlib's TorchSquashedGaussian has no entropy and no KL, which PPO needs:
        KL       the Gaussians' (the squashing is a bijection, which keeps the KL);
        entropy  of the squashed distribution, estimated from _ENTROPY_DRAWS draws: the Gaussian's entropy plus the
                 mean log-derivative of the squashing. Not the Gaussian's alone: it grows without end with the
                 spread, while the squashed distribution's falls once its draws pile at the map edges.
    """

    def entropy(self) -> torch.Tensor:
        draws = self._dist.rsample((_ENTROPY_DRAWS,))
        # log of d/dx [(tanh(x) + 1) / 2 * (high - low) + low] = log((high - low) / 2) + log(1 - tanh(x)²), written
        # log(1 - tanh(x)²) = 2 (log 2 - x - softplus(-2x)) to stay finite for large |x|.
        log_derivative = math.log((self.high - self.low) / 2) + 2 * (
            math.log(2) - draws - nn.functional.softplus(-2 * draws)
        )
        return self._dist.entropy().sum(-1) + log_derivative.sum(-1).mean(0)

    def kl(self, other: "_BoundedTarget") -> torch.Tensor:
        return torch.distributions.kl_divergence(self._dist, other._dist).sum(-1)

    def to_deterministic(self) -> TorchDeterministic:
        # The squashed mean: RLlib's would give the Gaussian's, off the map.
        return TorchDeterministic(loc=self._squash(self.loc))


def action_distribution_class(action_space) -> type[TorchMultiDistribution]:
    """The distribution of an action {"command": Discrete, "target": Box}: categorical command, bounded target.

    Its to_deterministic gives one log-probability per sample, usable without exploration (evaluation, display).
    """
    target_space = action_space["target"]
    low, high = float(target_space.low.min()), float(target_space.high.max())
    if not (np.all(target_space.low == low) and np.all(target_space.high == high)):
        raise ValueError(f"the target needs the same bounds on every dimension: {target_space}")

    class Target(_BoundedTarget):
        @classmethod
        def from_logits(cls, logits: torch.Tensor, **kwargs) -> "Target":
            return super().from_logits(logits, low=low, high=high, **kwargs)

    command_logits = int(TorchCategorical.required_input_dim(action_space["command"]))
    target_logits = int(Target.required_input_dim(target_space))
    # The Dict space's order (sorted keys): command, then target.
    partial_class = TorchMultiDistribution.get_partial_dist_cls(
        space=action_space,
        child_distribution_cls_struct={"command": TorchCategorical, "target": Target},
        input_lens=[command_logits, target_logits],
    )

    class Distribution(partial_class):
        def to_deterministic(self) -> TorchMultiDistribution:
            children = [
                _PerSampleDeterministic(loc=child.to_deterministic().loc) for child in self._flat_child_distributions
            ]
            return TorchMultiDistribution(tree.unflatten_as(self._original_struct, children))

    return Distribution


class BeyondAllReasonModule(TorchRLModule, ValueFunctionAPI, TargetNetworkAPI, InferenceOnlyAPI):
    @override(TorchRLModule)
    def get_inference_action_dist_cls(self) -> type[TorchDistribution]:
        return action_distribution_class(self.action_space)

    @override(TorchRLModule)
    def setup(self) -> None:
        config = self.model_config
        activation_class = config.get("activation_function_class", nn.ReLU)
        spaces = self.observation_space.spaces
        if "actor_self_chassis" not in spaces:
            raise ValueError(
                "BeyondAllReasonModule reads the observation version 3 (ObservationConfiguration(version=3)); the "
                "policies of versions 1 and 2 play from their exported ONNX"
            )

        # ── Token sizes ───────────────────────────────────────────────────────────
        d_level1: int = config.get("d_level1", 64)
        d_level2: int = config.get("d_level2", d_level1)
        d_level3: int = config.get("d_level3", d_level1)
        self._d_level1, self._d_level2, self._d_level3 = d_level1, d_level2, d_level3
        self._queries_per_category: int = config.get("number_queries_per_category", 1)
        self._number_of_enemy_alliances = enemy_alliance_slots(spaces, "actor")

        # ── Action space ──────────────────────────────────────────────────────────
        self._n_commands: int = self.action_space["command"].n
        action_output_dim: int = self.get_inference_action_dist_cls().required_input_dim(self.action_space)

        # ── Level 1 ───────────────────────────────────────────────────────────────
        self.actor_entity_encoder = EntityEncoder(
            n_chassis=spaces["actor_self_chassis"].shape[0],
            n_state=spaces["actor_self_state"].shape[0],
            n_weapon=spaces["actor_self_weapons"].shape[1],
            d_level1=d_level1,
            entity_projector_hidden_sizes=config.get("entity_projector_hidden_sizes", [64]),
            weapon_projector_hidden_sizes=config.get("weapon_projector_hidden_sizes", [32]),
            number_entity_attention_heads=config.get("number_entity_attention_heads", 1),
            activation_function_class=activation_class,
        )

        # ── Level 2: the queries from t_self, one summary for the ally alliance, one for every enemy alliance ──
        for name in QUERY_LISTS:
            setattr(
                self,
                f"actor_query_{name}",
                create_dense_architecture(
                    input_dimension=d_level1,
                    configuration_hidden_layers=config.get("category_query_hidden_sizes", [d_level1]),
                    output_dimension=self._queries_per_category * d_level2,
                    activation_function_class=activation_class,
                ),
            )
        summary = dict(
            d_level1=d_level1,
            d_level2=d_level2,
            d_output=d_level3,
            number_queries=self._queries_per_category,
            number_category_attention_heads=config.get("number_category_attention_heads", 1),
            hidden_sizes=config.get("alliance_summary_hidden_sizes", [d_level3]),
            activation_function_class=activation_class,
        )
        self.actor_ally_alliance_summary = AllianceSummary(**summary)
        self.actor_enemy_alliance_summary = AllianceSummary(**summary)

        # ── Level 3 ───────────────────────────────────────────────────────────────
        self.actor_self_projection = nn.Linear(d_level1, d_level3)
        self.actor_context_projector = create_dense_architecture(
            input_dimension=spaces["context"].shape[0],
            configuration_hidden_layers=config.get("context_projector_hidden_sizes", []),
            output_dimension=d_level3,
            activation_function_class=activation_class,
        )
        self.actor_terrain_encoder = TerrainEncoder(
            terrain_height=spaces["terrain"].shape[0],
            terrain_width=spaces["terrain"].shape[1],
            d_level3=d_level3,
            cnn_channels=config.get("terrain_cnn_channels", [16, 32, 32]),
            activation_function_class=activation_class,
        )
        self.actor_role_embeddings = nn.Parameter(torch.randn(5, d_level3) * 0.02)
        n_global_heads: int = config.get("number_global_attention_heads", 1)
        assert d_level3 % n_global_heads == 0, (
            f"d_level3 ({d_level3}) must be divisible by number_global_attention_heads ({n_global_heads})"
        )
        self.actor_global_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_level3,
                nhead=n_global_heads,
                dim_feedforward=config.get("global_feedforward_size", 128),
                dropout=0.0,
                batch_first=True,
            ),
            num_layers=config.get("number_global_attention_layers", 1),
            enable_nested_tensor=False,  # the padding mask with nested tensors does not export
        )

        # ── Action head ───────────────────────────────────────────────────────────
        self.action_head = create_dense_architecture(
            input_dimension=d_level3,
            configuration_hidden_layers=config.get("action_hidden_sizes", [64, 32]),
            output_dimension=action_output_dim,
            activation_function_class=activation_class,
        )

        # ── Centralized critic (fully separate weights) ────────────────────────────
        # Its observation: model_config["critic_observation_space"] when the environment gives it apart, once per
        # alliance (RayMultiAgentEnvironment with critic_observation_once_per_alliance), else the agents'.
        critic_space = config.get("critic_observation_space") or self.observation_space
        self.centralized_critic = CentralizedCritic(critic_space, config, activation_class)

        self.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        # Without Ray (a team played by a checkpoint, in scripts/play_games.py): is_env_runner_process would start it.
        if ray.is_initialized() and not is_env_runner_process():
            print(self)

    # ── Encoding ──────────────────────────────────────────────────────────────────

    def _queries(self, actor: nn.Module, name: str, self_token: torch.Tensor) -> torch.Tensor:
        """The K queries of one list kind, made from the unit's own token: (B, K, d_level2)."""
        return getattr(actor, f"actor_query_{name}")(self_token).reshape(
            self_token.shape[0], self._queries_per_category, self._d_level2
        )

    def _encode(self, obs: dict[str, torch.Tensor], actor: nn.Module) -> torch.Tensor:
        """The actor's three levels: the unit's own token after attention, (B, d_level3).

        ``actor``: whose networks encode, the module itself or its target copy (_target_actor, APPO)."""
        device = next(self.parameters()).device
        obs = {key: value.to(device).float() for key, value in obs.items()}
        B: int = obs["actor_self_chassis"].shape[0]

        # Level 1: the unit itself
        self_token = actor.actor_entity_encoder(
            obs["actor_self_chassis"], obs["actor_self_state"], obs["actor_self_weapons"], obs["actor_self_weapon_mask"]
        )  # (B, d_level1)

        # Level 2: one token per alliance
        ally = encode_alliance_lists(actor.actor_entity_encoder, obs, "actor_ally_alliance", self._d_level1)
        tokens = [
            actor.actor_self_projection(self_token),
            actor.actor_ally_alliance_summary(
                *ally,
                self._queries(actor, "ally_units", self_token),
                self._queries(actor, "ally_buildings", self_token),
            ),
        ]
        roles = [SELF, ALLY_ALLIANCE]
        padding = [torch.zeros(B, dtype=torch.bool, device=device)] * 2
        enemy_unit_queries = self._queries(actor, "enemy_units", self_token)
        enemy_building_queries = self._queries(actor, "enemy_buildings", self_token)
        for m in range(1, self._number_of_enemy_alliances + 1):
            enemy = encode_alliance_lists(actor.actor_entity_encoder, obs, f"actor_enemy_alliance_{m}", self._d_level1)
            tokens.append(actor.actor_enemy_alliance_summary(*enemy, enemy_unit_queries, enemy_building_queries))
            roles.append(ENEMY_ALLIANCE)
            padding.append(empty_slots(enemy[-1]))
        tokens += [actor.actor_context_projector(obs["context"]), actor.actor_terrain_encoder(obs["terrain"])]
        roles += [CONTEXT, TERRAIN]
        padding += [torch.zeros(B, dtype=torch.bool, device=device)] * 2

        # Level 3: t_self at position 0, read after attention
        sequence = torch.stack(tokens, dim=1) + actor.actor_role_embeddings[roles]  # (B, M + 4, d_level3)
        attended = actor.actor_global_transformer(sequence, src_key_padding_mask=torch.stack(padding, dim=1))
        return attended[:, 0]

    # ── RLlib interface ───────────────────────────────────────────────────────────

    @override(TorchRLModule)
    def _forward(self, batch: dict[str, Any], **kwargs) -> dict[str, Any]:
        return {Columns.ACTION_DIST_INPUTS: self._action_distribution_inputs(batch, self)}

    def _action_distribution_inputs(self, batch: dict[str, Any], actor: nn.Module) -> torch.Tensor:
        """The action distribution's inputs from ``actor``'s networks (the module's or its target copy's)."""
        embedding = self._encode(batch[Columns.OBS], actor)  # (B, d_level3)
        raw_inputs = actor.action_head(embedding)  # (B, action_output_dim)

        # The Dict action space {"command": Discrete(n), "target": Box(2,)} is serialised
        # alphabetically by RLlib → command logits first, then target parameters.
        command_logits = raw_inputs[:, : self._n_commands]  # (B, n_commands)
        target_params = raw_inputs[:, self._n_commands :]  # (B, 4)

        # Set forbidden commands to −∞ so the Categorical assigns them zero probability.
        command_mask = batch[Columns.OBS]["command_mask"].to(embedding.device).float()
        masked_logits = command_logits.masked_fill(command_mask == 0.0, float("-inf"))
        return torch.cat([masked_logits, target_params], dim=-1)

    # ── Target network (APPO) ─────────────────────────────────────────────────────
    # A delayed copy of the actor (every actor_* network and the action head; the critic has none), made by the
    # learner only (make_target_networks): the env runners' modules have none, and get_non_inference_attributes keeps
    # it out of the weights sent to them.

    def _actor_networks(self) -> nn.Module:
        """The actor's networks gathered in one container, under their own names (not registered in the module: the
        names of its parameters do not change)."""
        container = nn.Module()
        for name, child in self.named_children():
            if name.startswith("actor_") or name == "action_head":
                container.add_module(name, child)
        container.register_parameter("actor_role_embeddings", self.actor_role_embeddings)
        return container

    @override(TargetNetworkAPI)
    def make_target_networks(self) -> None:
        self._target_actor = make_target_network(self._actor_networks())

    @override(TargetNetworkAPI)
    def get_target_network_pairs(self) -> list[tuple[nn.Module, nn.Module]]:
        return [(self._actor_networks(), self._target_actor)]

    @override(TargetNetworkAPI)
    def forward_target(self, batch: dict[str, Any], **kwargs) -> dict[str, Any]:
        return {TARGET_NETWORK_ACTION_DIST_INPUTS: self._action_distribution_inputs(batch, self._target_actor)}

    @override(InferenceOnlyAPI)
    def get_non_inference_attributes(self) -> list[str]:
        return ["_target_actor"]

    @override(ValueFunctionAPI)
    def compute_values(
        self,
        batch: dict[str, Any],
        embeddings: Any | None = None,
    ) -> torch.Tensor:
        # The value of the unit's alliance, seen from no unit: the same for every unit of an alliance.
        return self.centralized_critic(batch[Columns.OBS])  # (B,)
