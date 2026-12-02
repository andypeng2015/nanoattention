"""Time baseline native, candidate native and matched MLX Parakeet on the same PCM."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import platform
import subprocess
from importlib.metadata import version

import mlx.core as mx
import numpy as np

from compare_encoders import Native, load_q8, read_wav, sha_file, summarize, transcribe


BACKENDS = ("baseline", "candidate", "mlx")


def difference(reference, actual):
    if reference.shape != actual.shape:
        raise ValueError(f"Shape mismatch: {reference.shape} vs {actual.shape}")
    if not (np.isfinite(actual).all() and np.isfinite(reference).all()):
        raise ValueError("Nonfinite tensor in parity check")
    residual = actual - reference
    return {
        "shape": list(actual.shape),
        "reference_peak": float(np.max(np.abs(reference))),
        "max_abs_difference": float(np.max(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(np.square(residual, dtype=np.float64)))),
        "bit_identical": reference.tobytes() == actual.tobytes(),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Shared library built from the baseline engine")
    parser.add_argument("--candidate", type=Path, required=True, help="Shared library built from the candidate engine")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=24, help="Measured repeats per clip and backend")
    parser.add_argument("--warmups", type=int, default=6, help="Untimed repetitions per clip and backend")
    parser.add_argument("--check-only", type=Path, action="append", default=[], help="Additional WAV used for validation only")
    parser.add_argument("clips", nargs="+", type=Path)
    args = parser.parse_args()
    if args.rounds < 6 or args.rounds % 6 or args.warmups < 1:
        parser.error("Choose a positive multiple of six measured rounds and at least one warmup")
    paths = args.clips + args.check_only
    if len({path.name for path in paths}) != len(paths):
        parser.error("WAV names must be unique")
    return args


def validate_outputs(run, path, pcm, check_only):
    by_name = {name: run(name, pcm, capture=True) for name in BACKENDS}
    _, tokens, text, (mel, hidden) = by_name["baseline"]
    sample = {
        "sha256": sha_file(path),
        "duration_s": len(pcm) / 16000,
        "token_ids": tokens,
        "text": text,
        "baseline_mel_hash": hashlib.sha256(mel.tobytes()).hexdigest(),
        "feature_comparison": {},
        "encoder_comparison": {},
        "validation_only": check_only,
        "trials": [],
    }
    for name in ("candidate", "mlx"):
        _, ids, transcript, (test_mel, test_hidden) = by_name[name]
        if ids != tokens or transcript != text:
            raise ValueError(f"{path.name} ({name}) differs from baseline: {ids!r}, {transcript!r}")
        sample["feature_comparison"][name] = difference(mel, test_mel)
        sample["encoder_comparison"][name] = difference(hidden, test_hidden)
    if by_name["candidate"][3][0].tobytes() != by_name["mlx"][3][0].tobytes():
        raise ValueError(f"{path.name}: candidate native and MLX frontend mismatch")
    print(f"Validated {path.name}: {len(pcm) / 16000:.3f} s, {len(tokens)} matching token IDs", flush=True)
    return sample


def measure(args, before, after, model, config):
    orderings = list(itertools.permutations(BACKENDS))
    pcms = {path.name: read_wav(path) for path in args.clips}

    def run(arm, pcm, capture=False):
        # Candidate and MLX share the frontend, RNN-T token convention and detokenizer.
        engine = before if arm == "baseline" else after
        backend = "mlx" if arm == "mlx" else "native"
        return transcribe(engine, model, pcm, backend, config, "mlx", capture=capture)

    samples = {
        path.name: validate_outputs(run, path, pcms[path.name], False)
        for path in args.clips
    }
    for path in args.check_only:
        samples[path.name] = validate_outputs(run, path, read_wav(path), True)

    for iteration in range(-args.warmups, args.rounds):
        slots = range(len(args.clips))
        for index in slots if iteration % 2 == 0 else reversed(slots):
            name = args.clips[index].name
            sample = samples[name]
            order = orderings[(iteration + 3 * index) % len(orderings)]
            trial = {"round": iteration + 1, "order": order}
            for arm in order:
                row, ids, text, _ = run(arm, pcms[name])
                if ids != sample["token_ids"] or text != sample["text"]:
                    raise ValueError(f"{name}: {arm} token or text mismatch in round {iteration+1}")
                trial[arm] = row
            if iteration >= 0:
                sample["trials"].append(trial)

    for name in pcms:
        sample = samples[name]
        order_counts = Counter(tuple(row["order"]) for row in sample["trials"])
        if len(order_counts) != 6 or set(order_counts.values()) != {args.rounds // 6}:
            raise ValueError(f"{name}: unbalanced ordering")
        sample["summary"] = {
            arm: summarize([row[arm] for row in sample["trials"]]) for arm in BACKENDS
        }
        medians = {arm: sample["summary"][arm]["total_ms"]["median"] for arm in BACKENDS}
        print(f"{name} median total ms: {medians}", flush=True)
    return samples


def main():
    args = parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
    word_bytes = max(len(piece.encode()) for piece in config["vocab"])
    results = {
        "platform": platform.platform(),
        "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "python": platform.python_version(),
        "mlx": version("mlx"),
        "parakeet_mlx": version("parakeet-mlx"),
        "baseline_bridge_sha256": sha_file(args.baseline),
        "candidate_bridge_sha256": sha_file(args.candidate),
        "safetensors_sha256": sha_file(args.checkpoint / "model.safetensors"),
        "config_sha256": sha_file(args.checkpoint / "config.json"),
        "model_config_sha256": sha_file(args.model_config),
        "batch": 1,
        "quantization": config["quantization"],
        "activation_dtype": "float32",
        "warmup_rounds": args.warmups,
        "measured_rounds": args.rounds,
        "clock": "time.perf_counter_ns",
        "scope": "Resident PCM through a synchronized transcript in host memory, including padding, features, encoder, decoding and detokenization. File I/O and model load excluded.",
        "ordering": "Each permutation equally often for each clip. Clip order reverses every round.",
        "mlx_decoder": "Token-only greedy, MLX model modules and the candidate build's frontend and detokenizer.",
    }
    mx.set_default_device(mx.gpu)
    model = load_q8(args.checkpoint, args.model_config)
    if model.training:
        raise ValueError("MLX model must run in evaluation mode")
    before = Native(args.baseline, args.checkpoint)
    try:
        after = Native(args.candidate, args.checkpoint)
        try:
            before.max_piece_bytes = after.max_piece_bytes = word_bytes
            results["samples"] = measure(args, before, after, model, config)
        finally:
            after.close()
    finally:
        before.close()
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
