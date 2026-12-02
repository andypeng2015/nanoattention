"""Load nanoattention's converted Parakeet Unified EN Q8_0 checkpoint into parakeet-mlx.

The MLX architecture comes from the matching upstream model_config.yaml. The native
safetensors file supplies *all* weights, biases and batch norm statistics. Affine
codes are repacked by byte view, with no rounding or re-quantization.
"""

import hashlib
import json
from pathlib import Path
import re

import mlx.core as mx
import mlx.nn as nn
from parakeet_mlx.utils import from_config
import yaml


CONFIG_SHA256 = "48d259867a9e0b823b0de7c219ba046e8b12328288c500002d16057220adabdc"


BLOCK_NAMES = {
    "norm_ff1": "norm_feed_forward1",
    "norm_ff2": "norm_feed_forward2",
    "norm_attn": "norm_self_att",
    "attn": "self_attn",
    "ff1": "feed_forward1",
    "ff2": "feed_forward2",
    "pointwise1": "pointwise_conv1",
    "pointwise2": "pointwise_conv2",
    "depthwise": "depthwise_conv",
    "bn": "batch_norm",
}
LSTM = "decoder.prediction.dec_rnn.lstm."


def mlx_name(key):
    if key.startswith("enc.blocks."):
        parts = key.split(".")
        return ".".join(
            ["encoder", "layers", parts[2], *(BLOCK_NAMES.get(p, p) for p in parts[3:])]
        )
    if key.startswith("enc.pre_encode."):
        return "encoder." + key.removeprefix("enc.")
    if key.startswith("pred.embed."):
        return "decoder.prediction.embed." + key.removeprefix("pred.embed.")
    if key.startswith("joint.out."):
        return "joint.joint_net.2." + key.removeprefix("joint.out.")
    if key.startswith(("joint.enc.", "joint.pred.")):
        return key
    match = re.fullmatch(r"pred\.lstm\.(\d+)\.(wx|wh)\.weight", key)
    if match:
        return LSTM + match[1] + (".Wx" if match[2] == "wx" else ".Wh")
    if re.fullmatch(r"pred\.lstm\.\d+\.bias", key):
        return LSTM + key.removeprefix("pred.lstm.")
    raise ValueError(f"Unexpected checkpoint key {key}")


def load_q8(checkpoint_dir, model_config_yaml):
    """Return an evaluated parakeet_mlx.ParakeetRNNT ready for float32 mel input."""
    checkpoint = Path(checkpoint_dir)
    config = json.loads((checkpoint / "config.json").read_text())
    yaml_bytes = Path(model_config_yaml).read_bytes()
    if hashlib.sha256(yaml_bytes).hexdigest() != CONFIG_SHA256:
        raise ValueError("Expected the pinned Unified English 0.6B model_config.yaml")
    architecture = yaml.safe_load(yaml_bytes)
    if (
        config["variant"] != "unified-en-0.6b"
        or config["head"] != "rnnt"
        or config["quantization"] != {"bits": 8, "group_size": 32}
        or config["vocab"] != architecture["joint"]["vocabulary"] + ["<blank>"]
    ):
        raise ValueError("Expected the matching Q8_0 Unified English RNN-T checkpoint")

    model = from_config(architecture)
    source = mx.load(str(checkpoint / "model.safetensors"))
    weights = {}
    packed_modules = set()
    for key in sorted(k for k in source if k.endswith(".scales")):
        path = key.removesuffix(".scales")
        target = mlx_name(path + ".weight")
        codes = source.pop(path + ".weight")
        scales = source.pop(key)
        biases = source.pop(path + ".biases")
        rows, cols = codes.shape
        if (
            codes.dtype != mx.uint8
            or cols % 32
            or scales.shape != (rows, cols // 32)
            or biases.shape != scales.shape
            or scales.dtype != mx.float16
            or biases.dtype != mx.float16
        ):
            raise ValueError(f"Invalid native affine tensors at {path}")
        # Four little-endian byte codes per uint32, with exactly the same G32 boundaries.
        packed = codes.view(mx.uint32)
        # FP32 arithmetic preserves the exact mathematical value of every GGUF d*q.
        scales, biases = scales.astype(mx.float32), biases.astype(mx.float32)
        if target.startswith(LSTM):
            # Stock nn.LSTM accepts dense Wx / Wh. Expand these four matrices once at load.
            weights[target] = mx.dequantize(packed, scales, biases, 32, 8)
        else:
            target_path = target.removesuffix(".weight")
            packed_modules.add(target_path)
            weights.update(
                {
                    target: packed,
                    target_path + ".scales": scales,
                    target_path + ".biases": biases,
                }
            )

    for key, value in source.items():
        target = mlx_name(key)
        if key.startswith("enc.pre_encode.conv.") and key.endswith(".weight"):
            value = value.transpose(0, 2, 3, 1)  # OIHW to OHWI
        elif ".conv.pointwise" in key and key.endswith(".weight"):
            value = value[:, None, :]  # OC to OKC
        elif ".conv.depthwise.weight" in key:
            value = value[:, :, None]  # channel, taps, one input per group
        if target in weights:
            raise ValueError(f"Duplicate target {target}")
        weights[target] = value.astype(mx.float32)

    # Select the stock QuantizedLinear/Embedding modules *before* loading any weights.
    # Their temporary initializer values are replaced in full by the strict load.
    found = set()

    def quantized(path, module):
        if path in packed_modules:
            if not isinstance(module, (nn.Linear, nn.Embedding)):
                raise TypeError(f"Unexpected quantized module {path}: {type(module)}")
            found.add(path)
            return {"bits": 8, "group_size": 32, "mode": "affine"}
        return False

    nn.quantize(model, class_predicate=quantized)
    if found != packed_modules or len(found) != 221:
        raise ValueError(f"Missing quantized modules: {packed_modules - found}")
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model


def greedy_tokens(model, features):
    """Greedy RNN-T over one [1,T,D] utterance; return IDs without alignment metadata.

    Until a token is emitted, the predictor and its recurrent state are fixed.
    Evaluate eight frame candidates at once and discard everything beyond the
    first emission. This reduces Python/Metal round trips without skipping any
    blank or changing the greedy rule. Cap emissions at ten per frame as in Zig.
    """
    if features.ndim != 3 or features.shape[0] != 1:
        raise ValueError("Expected encoder features with shape [1,T,D]")
    frames = model.joint.enc(features)[0]
    blank = len(model.vocabulary)
    tokens = []
    frame = symbols = 0
    prediction, next_state = model.decoder(None)
    predictor = model.joint.pred(prediction)[0]
    while frame < frames.shape[0]:
        hidden = mx.maximum(frames[frame : frame + 8] + predictor, 0)
        choices = mx.argmax(model.joint.joint_net[2](hidden), axis=-1).tolist()
        for token in choices:
            if token == blank:
                frame += 1
                symbols = 0
                continue
            tokens.append(token)
            prediction, next_state = model.decoder(mx.array([[token]]), next_state)
            predictor = model.joint.pred(prediction)[0]
            symbols += 1
            if symbols == 10:
                frame += 1
                symbols = 0
            break
    return tokens


def verify_loaded(model, checkpoint_dir):
    """Compare every post-load MLX parameter with its source, chunking dense LSTMs."""
    from collections import Counter
    import numpy as np
    from mlx.utils import tree_flatten

    params = dict(tree_flatten(model.parameters()))
    native = mx.load(str(Path(checkpoint_dir) / "model.safetensors"))
    covered = set()
    counts = Counter()

    def equal(target, actual, want):
        if not np.array_equal(actual, want):
            raise ValueError(f"Post-load parameter content differs: {target}")
        covered.add(target)

    for native_key in sorted(native):
        if native_key.endswith((".biases", ".scales")):
            continue
        name = mlx_name(native_key)
        actual = np.asarray(params[name])
        want = np.asarray(native[native_key])
        if want.dtype == np.uint8:
            path = native_key.removesuffix(".weight")
            scales = np.asarray(native[path + ".scales"])
            biases = np.asarray(native[path + ".biases"])
            if name.startswith(LSTM):
                for r in range(0, actual.shape[0], 32):
                    sl = slice(r, r + 32)
                    signed = want[sl].reshape(-1, 32).astype(np.float32) - 128
                    expected = (signed * scales[sl].reshape(-1, 1)).reshape(
                        actual[sl].shape
                    )
                    equal(name, actual[sl], expected)
                counts["expanded_lstm_matrices"] += 1
            else:
                path = name.removesuffix(".weight")
                equal(name, actual.view(np.uint8), want)
                equal(path + ".scales", np.asarray(params[path + ".scales"]), scales)
                equal(path + ".biases", np.asarray(params[path + ".biases"]), biases)
                counts["packed_matrices"] += 1
            counts["verified_quantized_elements"] += want.size
        else:
            if native_key.startswith("enc.pre_encode.conv.") and native_key.endswith(
                ".weight"
            ):
                actual = actual.transpose(0, 3, 1, 2)
            elif ".conv.pointwise" in native_key and native_key.endswith(".weight"):
                actual = actual[:, 0, :]
            elif ".conv.depthwise.weight" in native_key:
                actual = actual[:, :, 0]
            equal(name, actual, want)
            counts["verified_dense_elements"] += want.size
    if covered != set(params):
        raise ValueError(f"Unaccounted MLX parameters: {set(params) - covered}")
    return dict(counts, verified_loaded_tensors=len(covered), training=model.training)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Directory from parakeet convert")
    parser.add_argument(
        "model_config",
        help="littlebearlabs/parakeet-unified-en-0.6b-mlx model_config.yaml at 9e77fe17",
    )
    args = parser.parse_args()
    # The check can run without using the GPU reserved for benchmarking.
    mx.set_default_device(mx.Device(mx.cpu))
    print(
        json.dumps(
            verify_loaded(load_q8(args.checkpoint, args.model_config), args.checkpoint)
        )
    )
