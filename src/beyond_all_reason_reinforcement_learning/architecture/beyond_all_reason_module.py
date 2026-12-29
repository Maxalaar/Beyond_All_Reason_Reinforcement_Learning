"""Hierarchical attention RLModule for Beyond All Reason combat scenarios, on the observation version 3
(documentation/architecture.pdf). Policies trained on versions 1 and 2 play from their exported ONNX.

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
        target   (a_x, a_z, b_x, b_z) → α = 1 + softplus(a), β = 1 + softplus(b), capped → one Beta per
                 coordinate, scaled to the target space (a point of the map), see _BetaTarget.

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
    centralized_critic              bool  False: no critic here, a policy whose critic is the one of several
                                          policies (BeyondAllReasonCritic, beyond_all_reason_critic.py)   (True)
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
    TorchDistribution,
    TorchMultiDistribution,
)
from ray.rllib.core.learner.utils import make_target_network
from ray.rllib.core.rl_module.apis import (
    TARGET_NETWORK_ACTION_DIST_INPUTS,
    InferenceOnlyAPI,
    TargetNetworkAPI,
    ValueFunctionAPI,
)
from ray.rllib.core.rl_module.torch import TorchRLModule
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


class _PerSampleDeterministic(TorchDeterministic):
    """A deterministic action has log-probability 0, one value per sample. RLlib's TorchDeterministic keeps the
    action dimensions ((B, 2) for the target), which TorchMultiDistribution.logp cannot add to the command's (B,)."""

    def logp(self, value: torch.Tensor, **kwargs) -> torch.Tensor:
        return torch.zeros(self.loc.shape[:1], device=self.loc.device)


# The largest α and β of the target's Beta: the policy's certainty stays finite (a standard deviation of ~1.6 % of
# the map's side at its middle, α = β = 500; ~0.1 % at an edge, α = 1, β = 1000).
TARGET_CONCENTRATION_MAXIMUM = 1000.0
# How far from the bounds a target is read: a Beta of α > 1 has density 0 at 0, and a draw rounded to the bound in
# float32 would have a log-probability of -inf.
_BOUND_MARGIN = 1e-6


class _BetaTarget(TorchDistribution):
    """The target point: one Beta per coordinate, scaled to [low, high] (the map). Every draw is a map point, and the
    edge is reached with finite parameters: no parameter can go to infinity. Until 2026-12-09, a Gaussian squashed by
    tanh, whose mean nothing bounded: the map edge is the tanh's infinity, and PPO large machine version_0's entropy fell
    to -22 before its KL and entropy became NaN (2026-12-06, documentation/experiments.md).

    α = 1 + softplus(a), β = 1 + softplus(b), at most TARGET_CONCENTRATION_MAXIMUM: above 1, a bell (or a slope to an
    edge), never the U of α, β < 1 whose density is infinite at the bounds. Entropy and KL: PyTorch's exact ones, plus
    the scaling's log(high - low) for the entropy. The classic distribution of bounded actions for PPO (Chou, Maturana
    and Scherer, 2017).
    """

    def __init__(self, concentration1: torch.Tensor, concentration0: torch.Tensor, low: float, high: float):
        self.low, self.high = low, high
        super().__init__(concentration1=concentration1, concentration0=concentration0)

    def _get_torch_distribution(self, concentration1, concentration0) -> torch.distributions.Distribution:
        return torch.distributions.Beta(concentration1, concentration0, validate_args=False)

    def _scale(self, unit: torch.Tensor) -> torch.Tensor:
        return self.low + (self.high - self.low) * unit

    def sample(self, *, sample_shape=None) -> torch.Tensor:
        return self._scale(self._dist.sample(sample_shape if sample_shape is not None else torch.Size()))

    def rsample(self, *, sample_shape=None) -> torch.Tensor:
        return self._scale(self._dist.rsample(sample_shape if sample_shape is not None else torch.Size()))

    def logp(self, value: torch.Tensor, **kwargs) -> torch.Tensor:
        unit = ((value - self.low) / (self.high - self.low)).clamp(_BOUND_MARGIN, 1 - _BOUND_MARGIN)
        return (self._dist.log_prob(unit) - math.log(self.high - self.low)).sum(-1)

    def entropy(self) -> torch.Tensor:
        return (self._dist.entropy() + math.log(self.high - self.low)).sum(-1)

    def kl(self, other: "_BetaTarget") -> torch.Tensor:
        return torch.distributions.kl_divergence(self._dist, other._dist).sum(-1)

    def to_deterministic(self) -> TorchDeterministic:
        # The mean: defined for every α, β (the mode is not, at α = β = 1).
        return TorchDeterministic(loc=self._scale(self._dist.mean))

    @staticmethod
    def required_input_dim(space, **kwargs) -> int:
        return int(np.prod(space.shape) * 2)

    @classmethod
    def from_logits(cls, logits: torch.Tensor, low: float = 0.0, high: float = 1.0, **kwargs) -> "_BetaTarget":
        concentrations = (1 + nn.functional.softplus(logits)).clamp(max=TARGET_CONCENTRATION_MAXIMUM)
        concentration1, concentration0 = concentrations.chunk(2, dim=-1)
        return cls(concentration1, concentration0, low, high)


def action_distribution_class(action_space) -> type[TorchMultiDistribution]:
    """The distribution of an action {"command": Discrete, "target": Box}: categorical command, Beta target bounded
    to its Box (_BetaTarget). Its to_deterministic gives one log-probability per sample, usable without exploration
    (evaluation, display)."""
    target_space = action_space["target"]
    low, high = float(target_space.low.min()), float(target_space.high.max())
    if not (np.all(target_space.low == low) and np.all(target_space.high == high)):
        raise ValueError(f"the target needs the same bounds on every dimension: {target_space}")

    class Target(_BetaTarget):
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


def use_exact_attention() -> None:
    """On CUDA, PyTorch's memory-efficient attention gave NaN gradients with a finite output (factories version_4,
    2026-12-25, a Quadro P6000: the critic's attention between alliances, 39 % of the minibatches once it appeared); the
    exact one gives none on the same weights. The sequences are a few tokens: nothing to save."""
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)


def widened_context(state: dict[str, Any], own: dict[str, torch.Tensor]) -> dict[str, Any]:
    """``state`` for the module of weights ``own``, whose context can have more features than when it was saved
    (observation version 3, before the length of the game): the new ones, at the end of the context, start with weights
    of 0, so that the policy and the critic give what they gave."""
    widened = dict(state)
    for name, value in state.items():
        # Its first layer, alone or followed by others.
        if name.endswith(("context_projector.weight", "context_projector.0.weight")) and name in own:
            missing = own[name].shape[1] - value.shape[1]
            if missing > 0:
                value = torch.as_tensor(value)
                widened[name] = torch.cat([value, value.new_zeros(value.shape[0], missing)], dim=1)
    return widened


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
        self.centralized_critic = None
        if config.get("centralized_critic", True):
            critic_space = config.get("critic_observation_space") or self.observation_space
            self.centralized_critic = CentralizedCritic(critic_space, config, activation_class)

        use_exact_attention()
        self.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        # Without Ray (a team played by a checkpoint, in scripts/play_games.py): is_env_runner_process would start it.
        if ray.is_initialized() and not is_env_runner_process():
            print(self)

    @override(TorchRLModule)
    def set_state(self, state: dict[str, Any]) -> None:
        """Also the weights of a policy whose context had fewer features (widened_context). A policy without critic
        leaves those of the critic (RLlib ignores the names a module has not)."""
        super().set_state(widened_context(state, self.state_dict()))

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
        if self.centralized_critic is None:
            raise ValueError("this policy has no critic (centralized_critic False): BeyondAllReasonCritic is its critic")
        # The value of the unit's alliance, seen from no unit: the same for every unit of an alliance.
        return self.centralized_critic(batch[Columns.OBS])  # (B,)
