"""BeyondAllReasonModule: its action distribution and its queries, without the engine."""

import pytest

pytest.importorskip("maxalaar_reinforcement_learning")

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from ray.rllib.core.columns import Columns  # noqa: E402

from beyond_all_reason_reinforcement_learning.architecture.beyond_all_reason_module import (  # noqa: E402
    BeyondAllReasonModule,
    action_distribution_class,
)

# As beyond_all_reason_environment's action space: a command and a target point.
ACTION_SPACE = gym.spaces.Dict({"command": gym.spaces.Discrete(5), "target": gym.spaces.Box(0, 1, (2,), np.float32)})
DISTRIBUTION_CLASS = action_distribution_class(ACTION_SPACE)


def logits(target_mean: float, target_log_standard_deviation: float, samples: int = 5) -> torch.Tensor:
    """Command logits at random, then (mean x, mean z, log std x, log std z) of the target before squashing."""
    target = torch.tensor([target_mean, target_mean, target_log_standard_deviation, target_log_standard_deviation])
    return torch.cat([torch.randn(samples, 5), target.expand(samples, 4)], dim=-1)


def test_deterministic_actions_have_one_log_probability_per_sample():
    # What RLlib's GetActions does without exploration (evaluation, display_episodes.py): it crashed with
    # "The size of tensor a (5) must match the size of tensor b (2)".
    assert DISTRIBUTION_CLASS.required_input_dim(ACTION_SPACE) == 9
    output = logits(0.0, 0.0)
    distribution = DISTRIBUTION_CLASS.from_logits(output)

    deterministic = distribution.to_deterministic()
    actions = deterministic.sample()
    assert deterministic.logp(actions).shape == (5,)
    assert torch.equal(actions["command"], output[:, :5].argmax(dim=-1))
    assert distribution.logp(distribution.sample()).shape == (5,)  # sampling (training) is unchanged


def test_every_target_drawn_is_a_map_point():
    # The mean where combined_arms_attack_nearest_ppo's policy drifted: (-4.4, -4.3), standard deviation ~5.
    distribution = DISTRIBUTION_CLASS.from_logits(logits(-4.4, np.log(5.0), samples=1000))
    targets = distribution.sample()["target"]
    assert targets.min() >= 0.0 and targets.max() <= 1.0
    assert torch.isfinite(distribution.logp(distribution.sample())).all()
    # Without exploration, the squashed mean: (tanh(0) + 1) / 2 = the map's middle for a mean of 0.
    middle = DISTRIBUTION_CLASS.from_logits(logits(0.0, 0.0)).to_deterministic().sample()["target"]
    assert torch.allclose(middle, torch.full_like(middle, 0.5))


def test_the_target_entropy_falls_when_its_draws_pile_at_the_map_edges():
    # The Gaussian's entropy grows without end with the spread; the squashed distribution's does not.
    def target_entropy(log_standard_deviation: float) -> float:
        distribution = DISTRIBUTION_CLASS.from_logits(logits(0.0, log_standard_deviation, samples=2000))
        command_entropy = torch.distributions.Categorical(logits=distribution._flat_child_distributions[0].logits)
        return float((distribution.entropy() - command_entropy.entropy()).mean())

    assert target_entropy(0.0) > target_entropy(-2.0)  # spreading over the map raises it
    assert target_entropy(0.0) > target_entropy(np.log(5.0))  # piling at the edges lowers it
    assert target_entropy(0.0) < 0.0  # on a map of side 1, at most log(1) = 0 per dimension


def test_the_kl_is_zero_between_equal_distributions_and_positive_otherwise():
    output = logits(0.3, -1.0)
    distribution = DISTRIBUTION_CLASS.from_logits(output)
    assert torch.allclose(distribution.kl(DISTRIBUTION_CLASS.from_logits(output)), torch.zeros(5), atol=1e-6)
    shifted = output.clone()
    shifted[:, 5:7] += 1.0
    assert (distribution.kl(DISTRIBUTION_CLASS.from_logits(shifted)) > 0).all()


def small_module(maximum_enemy_alliances: int | None = None, **model_config):
    from beyond_all_reason_environment.controllers import Agent, AttackNearest
    from beyond_all_reason_environment.game import GameConfiguration
    from beyond_all_reason_environment.reinforcement_learning_environment import ReinforcementLearningEnvironment
    from beyond_all_reason_environment.reinforcement_learning_environment_configuration import (
        ObservationConfiguration,
        ReinforcementLearningEnvironmentConfiguration,
    )
    from beyond_all_reason_environment.scenarios import combined_arms_arena

    controllers = [Agent(), *[AttackNearest()] * (len(combined_arms_arena.teams) - 1)]
    configuration = ReinforcementLearningEnvironmentConfiguration(
        game=GameConfiguration(combined_arms_arena, controllers), observation=ObservationConfiguration(version=3, maximum_enemy_alliances=maximum_enemy_alliances),
    )
    environment = ReinforcementLearningEnvironment(configuration)
    torch.manual_seed(0)
    module = BeyondAllReasonModule(
        observation_space=environment.observation_space("team0_unit_0"),
        action_space=environment.action_space("team0_unit_0"),
        model_config={
            "d_level1": 16,
            "critic_d": 16,
            "terrain_cnn_channels": [4],
            "action_hidden_sizes": [16],
            **model_config,
        },
    ).cpu()
    return module, environment.observation_space("team0_unit_0")


def batch_of(space, size: int) -> dict:
    space.seed(0)
    samples = [space.sample() for _ in range(size)]
    for sample in samples:
        sample["command_mask"][:] = 1.0
    return {key: torch.from_numpy(np.stack([sample[key] for sample in samples])) for key in space.spaces}


def test_the_units_ask_each_list_with_queries_made_from_their_own_token():
    module, space = small_module(number_queries_per_category=3)
    # No learned query in the actor; the centralized critic, which observes from no unit, keeps its own.
    learned = [name for name, _ in module.named_parameters() if "learned_queries" in name]
    assert learned and all(name.startswith("centralized_critic.") for name in learned)

    batch = batch_of(space, 4)
    with torch.no_grad():
        outputs = module.forward_inference({Columns.OBS: batch})[Columns.ACTION_DIST_INPUTS]
        # The same entities seen by another unit: the list tokens change through the queries alone.
        self_token = module.actor_entity_encoder(
            batch["actor_self_chassis"],
            batch["actor_self_state"],
            batch["actor_self_weapons"],
            batch["actor_self_weapon_mask"],
        )
        queries = module.actor_query_enemy_units(self_token).reshape(4, 3, 16)
    assert outputs.shape == (4, 9)
    assert not torch.allclose(queries[0], queries[1])


def test_the_policy_with_several_queries_per_category_exports(tmp_path):
    pytest.importorskip("onnxruntime")
    from maxalaar_reinforcement_learning.export.policy_export import export_policy

    module, _ = small_module(number_queries_per_category=2)
    export_policy(module, tmp_path)
    assert (tmp_path / "policy.onnx").is_file()


def outputs_and_values(module, batch):
    with torch.no_grad():
        outputs = module.forward_inference({Columns.OBS: batch})[Columns.ACTION_DIST_INPUTS]
        values = module.compute_values({Columns.OBS: batch})
    return outputs, values


def empty_the_slot(batch: dict, slot: int) -> None:
    """No alliance in the enemy alliance slot ``slot``, for the actor and the critic: masks and counts at zero."""
    for key, value in batch.items():
        if f"enemy_alliance_{slot}_" in key and (key.endswith("_mask") or key.endswith("_counts")):
            value.zero_()


def test_the_empty_enemy_alliance_slots_change_nothing():
    one_slot, space_one = small_module()
    three_slots, space_three = small_module(maximum_enemy_alliances=3)
    three_slots.load_state_dict(one_slot.state_dict())  # no weight per slot: the same network
    batch = batch_of(space_three, 4)
    for slot in (2, 3):
        empty_the_slot(batch, slot)
    outputs, values = outputs_and_values(three_slots, batch)
    expected_outputs, expected_values = outputs_and_values(one_slot, {key: batch[key] for key in space_one.spaces})
    assert torch.allclose(outputs, expected_outputs, atol=1e-5)
    assert torch.allclose(values, expected_values, atol=1e-5)


def test_the_enemy_alliances_are_interchangeable():
    module, space = small_module(maximum_enemy_alliances=2)
    batch = batch_of(space, 4)
    swapped = {}
    for key, value in batch.items():
        swapped[key.replace("enemy_alliance_1_", "enemy_alliance_#_").replace("enemy_alliance_2_", "enemy_alliance_1_").replace("enemy_alliance_#_", "enemy_alliance_2_")] = value
    outputs, values = outputs_and_values(module, batch)
    swapped_outputs, swapped_values = outputs_and_values(module, swapped)
    assert torch.allclose(outputs, swapped_outputs, atol=1e-5)
    assert torch.allclose(values, swapped_values, atol=1e-5)
    # But the alliances themselves matter: another enemy alliance changes the outputs.
    empty_the_slot(swapped, 2)
    assert not torch.allclose(outputs, outputs_and_values(module, swapped)[0], atol=1e-5)


def test_the_counts_reach_the_action_and_the_value():
    module, space = small_module()
    batch = batch_of(space, 4)
    outputs, values = outputs_and_values(module, batch)
    for key in batch:
        if key.endswith("enemy_alliance_1_counts"):
            batch[key] = batch[key] + 2.0  # about 7 times more enemies: log(1 + n) + 2
    larger_outputs, larger_values = outputs_and_values(module, batch)
    assert not torch.allclose(outputs, larger_outputs, atol=1e-5)
    assert not torch.allclose(values, larger_values, atol=1e-5)


def test_the_critic_can_have_its_observation_apart():
    """As with critic_observation_once_per_alliance: the actor on the agents' observation without the critic's keys,
    the critic on critic_observation_space; the same outputs as one module seeing everything."""
    from beyond_all_reason_environment.controllers import Agent, AttackNearest
    from beyond_all_reason_environment.game import GameConfiguration
    from beyond_all_reason_environment.reinforcement_learning_environment_configuration import (
        ObservationConfiguration,
        ReinforcementLearningEnvironmentConfiguration,
    )
    from beyond_all_reason_environment.scenarios import combined_arms_arena
    from gymnasium import spaces

    from beyond_all_reason_reinforcement_learning.ray_multi_agent_environment import critic_observation_space

    whole, space = small_module()
    configuration = ReinforcementLearningEnvironmentConfiguration(
        game=GameConfiguration(combined_arms_arena, [Agent(), *[AttackNearest()] * (len(combined_arms_arena.teams) - 1)]),
        observation=ObservationConfiguration(version=3),
    )
    critic_space = critic_observation_space(configuration)
    assert set(critic_space) == {key for key in space.spaces if key.startswith("critic_")} | {"context", "terrain"}
    actor_space = spaces.Dict({key: box for key, box in space.spaces.items() if not key.startswith("critic_")})
    apart = BeyondAllReasonModule(
        observation_space=actor_space,
        action_space=whole.action_space,
        model_config={**whole.model_config, "critic_observation_space": critic_space},
    ).cpu()
    apart.load_state_dict(whole.state_dict())

    batch = batch_of(space, 4)
    actor_batch = {key: value for key, value in batch.items() if key in actor_space.spaces}
    critic_batch = {key: value for key, value in batch.items() if key in critic_space.spaces}
    with torch.no_grad():
        assert torch.allclose(
            apart.forward_inference({Columns.OBS: actor_batch})[Columns.ACTION_DIST_INPUTS],
            whole.forward_inference({Columns.OBS: batch})[Columns.ACTION_DIST_INPUTS],
        )
        assert torch.allclose(
            apart.compute_values({Columns.OBS: critic_batch}), whole.compute_values({Columns.OBS: batch})
        )


def test_the_target_actor_is_a_delayed_copy_kept_from_the_env_runners():
    # APPO: the learner makes a copy of the actor (make_target_networks), which RLlib updates from time to time.
    from ray.rllib.core.learner.utils import update_target_network
    from ray.rllib.core.rl_module.apis import TARGET_NETWORK_ACTION_DIST_INPUTS

    module, space = small_module()
    names = set(module.state_dict())
    module.make_target_networks()
    # The module's own parameters keep their names (checkpoints, ONNX); the copy is apart, under _target_actor, and
    # leaves out the critic.
    assert set(module.state_dict()) - names == {key for key in module.state_dict() if key.startswith("_target_actor.")}
    assert not any("critic" in key for key in module.state_dict() if key.startswith("_target_actor."))
    assert not any(parameter.requires_grad for parameter in module._target_actor.parameters())

    batch = {Columns.OBS: batch_of(space, 4)}
    with torch.no_grad():
        target = module.forward_target(batch)[TARGET_NETWORK_ACTION_DIST_INPUTS]
        # Close, not equal: the copy's computation can differ in the last bits (7e-8 on one machine, 0 on another).
        assert torch.allclose(target, module.forward_train(batch)[Columns.ACTION_DIST_INPUTS])
        for parameter in module.parameters():
            if parameter.requires_grad:
                parameter.add_(0.1)
        assert torch.equal(module.forward_target(batch)[TARGET_NETWORK_ACTION_DIST_INPUTS], target)
        [(main, copy)] = module.get_target_network_pairs()
        update_target_network(main_net=main, target_net=copy, tau=1.0)
        assert torch.allclose(
            module.forward_target(batch)[TARGET_NETWORK_ACTION_DIST_INPUTS],
            module.forward_train(batch)[Columns.ACTION_DIST_INPUTS],
        )
    # The weights sent to the env runners, whose modules have no copy.
    assert set(module.get_state(inference_only=True)) == names
