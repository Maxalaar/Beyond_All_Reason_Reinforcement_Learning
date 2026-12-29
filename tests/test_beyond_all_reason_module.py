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


def logits(target_a: float, target_b: float, samples: int = 5) -> torch.Tensor:
    """Command logits at random, then the target's (a x, a z, b x, b z): α = 1 + softplus(a), β = 1 + softplus(b)."""
    target = torch.tensor([target_a, target_a, target_b, target_b])
    return torch.cat([torch.randn(samples, 5), target.expand(samples, 4)], dim=-1)


def target_entropy(distribution) -> torch.Tensor:
    command_entropy = torch.distributions.Categorical(logits=distribution._flat_child_distributions[0].logits)
    return distribution.entropy() - command_entropy.entropy()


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
    distribution = DISTRIBUTION_CLASS.from_logits(logits(-3.0, 4.0, samples=1000))
    targets = distribution.sample()["target"]
    assert targets.min() >= 0.0 and targets.max() <= 1.0
    assert torch.isfinite(distribution.logp(distribution.sample())).all()
    # Without exploration, the mean: α = β gives the map's middle.
    middle = DISTRIBUTION_CLASS.from_logits(logits(0.0, 0.0)).to_deterministic().sample()["target"]
    assert torch.allclose(middle, torch.full_like(middle, 0.5))


def test_a_policy_sure_of_a_target_at_the_map_edge_stays_finite():
    # What diverged with the squashed Gaussian (PPO large machine version_0, 2026-12-06): a policy more and more sure
    # of the edge pushed its mean to infinity, then its KL and entropy became NaN. Here its outputs grow without end
    # and α, β stop at TARGET_CONCENTRATION_MAXIMUM.
    for size in (10.0, 1e3, 1e6, 1e30):
        output = logits(-size, size, samples=1000).requires_grad_()
        distribution = DISTRIBUTION_CLASS.from_logits(output)
        targets = distribution.sample()
        assert targets["target"].min() >= 0.0
        if size >= 1e3:  # α = 1, β = 1000: at the edge x = z = 0
            assert targets["target"].max() <= 0.02
        # A draw exactly on the edge, as float32 can round one, and the opposite edge, far from the policy.
        for value in (0.0, 1.0):
            edge = {"command": targets["command"], "target": torch.full_like(targets["target"], value)}
            assert torch.isfinite(distribution.logp(edge)).all()
        logp = distribution.logp(targets)
        entropy = distribution.entropy()
        kl = distribution.kl(DISTRIBUTION_CLASS.from_logits(logits(0.0, 0.0, samples=1000)))
        assert torch.isfinite(logp).all() and torch.isfinite(entropy).all() and torch.isfinite(kl).all()
        (logp.sum() + entropy.sum() + kl.sum()).backward()
        assert torch.isfinite(output.grad).all()
    # The certainty is bounded: the target's entropy has a floor.
    assert target_entropy(distribution).min() > -20.0


def test_the_target_entropy_is_largest_for_a_target_spread_over_the_map():
    # α = β = 1 (a, b → -∞) is uniform: on a map of side 1, log(1) = 0 per dimension, the most there is.
    uniform = float(target_entropy(DISTRIBUTION_CLASS.from_logits(logits(-30.0, -30.0))).mean())
    assert abs(uniform) < 1e-4
    assert float(target_entropy(DISTRIBUTION_CLASS.from_logits(logits(0.0, 0.0))).mean()) < uniform
    assert float(target_entropy(DISTRIBUTION_CLASS.from_logits(logits(5.0, 5.0))).mean()) < float(
        target_entropy(DISTRIBUTION_CLASS.from_logits(logits(0.0, 0.0))).mean()
    )


def test_the_kl_is_zero_between_equal_distributions_and_positive_otherwise():
    output = logits(0.3, -1.0)
    distribution = DISTRIBUTION_CLASS.from_logits(output)
    assert torch.allclose(distribution.kl(DISTRIBUTION_CLASS.from_logits(output)), torch.zeros(5), atol=1e-6)
    shifted = output.clone()
    shifted[:, 5:7] += 1.0
    assert (distribution.kl(DISTRIBUTION_CLASS.from_logits(shifted)) > 0).all()


def small_module(maximum_enemy_alliances: int | None = None, version: int = 3, **model_config):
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
        game=GameConfiguration(combined_arms_arena, controllers),
        observation=ObservationConfiguration(version=version, maximum_enemy_alliances=maximum_enemy_alliances),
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


def test_a_policy_goes_on_with_the_length_of_the_game_in_its_context():
    """The weights of a policy of version 3 in a module of version 4: the same outputs and values, whatever the length;
    then the length can be learnt."""
    before, space_before = small_module()
    after, space_after = small_module(version=4)
    weights = {name: value.numpy() for name, value in before.state_dict().items()}  # as RLlib saves them
    after.set_state(weights)
    batch = batch_of(space_after, 4)
    old_batch = {**batch, "context": batch["context"][:, :-1]}
    assert old_batch["context"].shape[1:] == space_before["context"].shape
    outputs, values = outputs_and_values(after, batch)
    expected_outputs, expected_values = outputs_and_values(before, old_batch)
    assert torch.allclose(outputs, expected_outputs, atol=1e-6) and torch.allclose(values, expected_values, atol=1e-6)

    output = after.forward_train({Columns.OBS: batch})[Columns.ACTION_DIST_INPUTS].sum()
    (output + after.compute_values({Columns.OBS: batch}).sum()).backward()
    for projector in (after.actor_context_projector, after.centralized_critic.context_projector):
        assert projector.weight.grad[:, -1].abs().sum() > 0
    # Its own weights come back as they are.
    with torch.no_grad():
        after.actor_context_projector.weight[:, -1] = 1.0
    again, _ = small_module(version=4)
    again.set_state(after.get_state())
    assert torch.equal(again.actor_context_projector.weight, after.actor_context_projector.weight)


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


def test_the_critic_of_several_policies_and_a_policy_without_critic_start_from_a_policy_with_its_critic():
    from beyond_all_reason_reinforcement_learning.architecture.beyond_all_reason_critic import BeyondAllReasonCritic

    module, space = small_module()
    state = module.get_state()
    configuration = {**module.model_config, "centralized_critic": False}
    torch.manual_seed(1)
    policy = BeyondAllReasonModule(
        observation_space=space, action_space=module.action_space, model_config=configuration
    ).cpu()
    critic = BeyondAllReasonCritic(
        observation_space=space, action_space=gym.spaces.Discrete(1), model_config=module.model_config
    ).cpu()
    batch = {Columns.OBS: batch_of(space, 4)}
    with torch.no_grad():
        assert not torch.allclose(critic.compute_values(batch), module.compute_values(batch))
        policy.set_state(state)
        critic.set_state(state)
        assert torch.equal(critic.compute_values(batch), module.compute_values(batch))
        assert torch.equal(critic.forward_train(batch)[Columns.VF_PREDS], module.compute_values(batch))
        assert torch.equal(
            policy.forward_inference(batch)[Columns.ACTION_DIST_INPUTS],
            module.forward_inference(batch)[Columns.ACTION_DIST_INPUTS],
        )
    # The two halves of the module, no weight twice.
    names = set(policy.state_dict()), set(critic.state_dict())
    assert names[0] | names[1] == set(state) and not names[0] & names[1]
    with pytest.raises(ValueError, match="no critic"):
        policy.compute_values(batch)
    with pytest.raises(ValueError, match="no critic"):
        critic.set_state(policy.get_state())
