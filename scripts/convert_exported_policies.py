"""Converts the policies exported before 2026-12-09 to the ONNX that gives the action itself.

Until then, policy.onnx gave the action distribution inputs (5 command logits, then the target's Gaussian before tanh:
mean x, mean z, log std x, log std z), and the code that played them knew the distribution. Since then the ONNX ends at
the deterministic action (Maxalaar_Reinforcement_Learning's export/policy_export.py), so the distribution changes
without breaking an exported policy. This script appends to each old ONNX what that distribution did without
exploration: the command's argmax, and the target's squashed mean, (tanh(mean) + 1) / 2 scaled to the map; then checks
it against the same computation in NumPy before replacing the files. Already converted policies are left as they are.

Run it from the repository root, on each machine for its own folder (synchronize_experiments.py then sends them):
    ./run.sh scripts/convert_exported_policies.py experiments/<machine>
To delete once every machine has converted its exported policies.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from maxalaar_reinforcement_learning.export.policy_export import sample_observations
from onnx import TensorProto, helper, numpy_helper
from ray.rllib.utils.serialization import gym_space_from_dict

OLD_OUTPUT = "action_distribution_inputs"
COMMAND, TARGET = "action.command", "action.target"


def converted_model(model: onnx.ModelProto, commands: int, low: float, high: float) -> onnx.ModelProto:
    """``model`` with the deterministic action in place of its distribution inputs."""
    graph = model.graph
    constants = {
        "conversion_command_start": [0],
        "conversion_command_end": [commands],
        "conversion_target_start": [commands],
        "conversion_target_end": [commands + 2],
        "conversion_axis": [1],
    }
    for name, value in constants.items():
        graph.initializer.append(numpy_helper.from_array(np.array(value, np.int64), name))
    for name, value in {
        "conversion_one": 1.0,
        "conversion_half_range": (high - low) / 2,
        "conversion_low": low,
        "conversion_high": high,
    }.items():
        graph.initializer.append(numpy_helper.from_array(np.array(value, np.float32), name))
    graph.node.extend(
        [
            helper.make_node(
                "Slice",
                [OLD_OUTPUT, "conversion_command_start", "conversion_command_end", "conversion_axis"],
                ["conversion_command_logits"],
            ),
            helper.make_node("ArgMax", ["conversion_command_logits"], [COMMAND], axis=1, keepdims=0),
            helper.make_node(
                "Slice",
                [OLD_OUTPUT, "conversion_target_start", "conversion_target_end", "conversion_axis"],
                ["conversion_target_mean"],
            ),
            helper.make_node("Tanh", ["conversion_target_mean"], ["conversion_tanh"]),
            helper.make_node("Add", ["conversion_tanh", "conversion_one"], ["conversion_shifted"]),
            helper.make_node("Mul", ["conversion_shifted", "conversion_half_range"], ["conversion_scaled"]),
            helper.make_node("Add", ["conversion_scaled", "conversion_low"], ["conversion_target"]),
            helper.make_node("Clip", ["conversion_target", "conversion_low", "conversion_high"], [TARGET]),
        ]
    )
    del graph.output[:]
    graph.output.extend(
        [
            helper.make_tensor_value_info(COMMAND, TensorProto.INT64, ["batch_size"]),
            helper.make_tensor_value_info(TARGET, TensorProto.FLOAT, ["batch_size", 2]),
        ]
    )
    onnx.checker.check_model(model)
    return model


def expected_actions(inputs: np.ndarray, commands: int, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    target = (np.tanh(inputs[:, commands : commands + 2]) + 1) / 2 * (high - low) + low
    return inputs[:, :commands].argmax(axis=1), np.clip(target, low, high)


def convert(directory: Path) -> bool:
    """Converts the exported policy of ``directory``; False if it already gives the action."""
    description_path = directory / "policy.json"
    description = json.loads(description_path.read_text())
    if "outputs" in description:
        return False
    if not description["action_distribution"].endswith(
        "beyond_all_reason_module.action_distribution_class.<locals>.Distribution"
    ):
        raise ValueError(f"{directory}: an action distribution this script does not know: {description['action_distribution']}")
    action_space = gym_space_from_dict(description["action_space"])
    commands = int(action_space["command"].n)
    target_space = action_space["target"]
    low, high = float(target_space.low.min()), float(target_space.high.max())
    if description["output"]["size"] != commands + 4 or target_space.shape != (2,):
        raise ValueError(f"{directory}: an output of {description['output']['size']} values, {commands + 4} expected")

    onnx_path = directory / description["onnx_file"]
    old_session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    model = converted_model(onnx.load(str(onnx_path)), commands, low, high)
    new_path = onnx_path.with_suffix(".converted.onnx")
    onnx.save(model, str(new_path))

    # The new ONNX against the old one followed by the same computation in NumPy, on observations at random.
    session = onnxruntime.InferenceSession(str(new_path), providers=["CPUExecutionProvider"])
    observation_space = gym_space_from_dict(description["observation_space"])
    for batch_size, seed in ((1, 1), (33, 2)):
        observations = sample_observations(observation_space, batch_size, seed)
        for name in observation_space.spaces:
            if name.endswith("command_mask"):
                observations[name][:, 0] = 1  # at least one command allowed
        feed = {entry["name"]: observations[entry["name"]] for entry in description["inputs"]}
        command, target = expected_actions(old_session.run([OLD_OUTPUT], feed)[0], commands, low, high)
        obtained_command, obtained_target = session.run([COMMAND, TARGET], feed)
        # equal_nan: a policy whose old ONNX already gave NaN (PPO large machine version_0's checkpoint_000287, the
        # one its restarts diverged from) gives the same NaN.
        if not (np.array_equal(command, obtained_command) and np.allclose(target, obtained_target, atol=1e-5, equal_nan=True)):
            new_path.unlink()
            raise ValueError(f"{directory}: the converted ONNX differs from the old one's action")

    description.pop("output")
    description.pop("action_distribution")
    description["outputs"] = [
        {"name": COMMAND, "action_path": ["command"], "shape": [], "dtype": "int64"},
        {"name": TARGET, "action_path": ["target"], "shape": [2], "dtype": "float32"},
    ]
    description["converted"] = (
        "2026-12-09, by scripts/convert_exported_policies.py: the deterministic action of the squashed Gaussian appended"
    )
    new_path.replace(onnx_path)
    description_path.write_text(json.dumps(description, indent=2))
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="Where to look for exported policies (policy.json), recursively")
    arguments = parser.parse_args()
    directories = sorted(path.parent for path in arguments.folder.rglob("policy.json"))
    converted = [directory for directory in directories if convert(directory)]
    print(f"{len(converted)} converted, {len(directories) - len(converted)} already giving the action")
    for directory in converted:
        print(f"  {directory}")
