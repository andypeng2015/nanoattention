"""Controlled native Metal vs parakeet-mlx encoder benchmark (batch one).

Both arms use identical input features, packed weights, and the same production
RNN-T decoder. Times cover a synchronous host-input to host-output boundary.
See README.md for dependencies and invocation.
"""

import argparse
import ctypes as C
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
import wave
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from parakeet_mlx_q8 import greedy_tokens, load_q8


F32 = C.POINTER(C.c_float)
U32 = C.POINTER(C.c_uint32)


def sha_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class Native:
    def __init__(self, library, checkpoint):
        self.lib = C.CDLL(str(library.resolve()))
        api = {
            "bench_load": (C.c_void_p, [C.c_char_p]),
            "bench_close": (None, [C.c_void_p]),
            "bench_mel": (F32, [C.c_void_p, F32, C.c_size_t, C.POINTER(C.c_size_t)]),
            "bench_encode": (F32, [C.c_void_p, F32, C.c_size_t, C.POINTER(C.c_size_t)]),
            "bench_free": (None, [F32, C.c_size_t]),
            "bench_text": (C.c_int, [C.c_void_p, U32, C.c_size_t, C.c_char_p, C.c_size_t]),
            "bench_decode": (C.c_ssize_t, [C.c_void_p, F32, C.c_size_t, U32, C.c_size_t, C.c_char_p, C.c_size_t]),
        }
        for name, (result, params) in api.items():
            fn = getattr(self.lib, name)
            fn.restype, fn.argtypes = result, params
        self.handle = self.lib.bench_load(bytes(checkpoint))
        if not self.handle:
            raise RuntimeError("Native model load failed")

    def close(self):
        self.lib.bench_close(self.handle)

    @contextmanager
    def floats(self, operation, x, columns):
        count = C.c_size_t()
        buf = operation(self.handle, x.ctypes.data_as(F32), x.size, C.byref(count))
        if not buf:
            raise RuntimeError(f"{operation.__name__} failed")
        try:
            yield np.ctypeslib.as_array(buf, shape=(count.value,)).reshape(-1, columns)
        finally:
            self.lib.bench_free(buf, count.value)

    def text(self, tokens):
        ids = (C.c_uint32 * len(tokens))(*tokens)
        buf = C.create_string_buffer(len(tokens) * self.max_piece_bytes + 1)
        if self.lib.bench_text(self.handle, ids, len(tokens), buf, len(buf)) != 0:
            raise RuntimeError("Detokenization failed")
        return buf.value.decode()

    def decode(self, enc):
        # The production decoder emits at most ten symbols per encoder frame.
        token_cap = enc.shape[0] * 10 + 1
        ids = (C.c_uint32 * token_cap)()
        text = C.create_string_buffer(token_cap * self.max_piece_bytes + 1)
        num = self.lib.bench_decode(self.handle, enc.ctypes.data_as(F32), enc.size,
                                    ids, len(ids), text, len(text))
        if num < 0:
            raise RuntimeError("Native decoder failed")
        return list(ids[:num]), text.value.decode()


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, 16000, 2):
            raise ValueError(f"{path}: requires 16 kHz mono signed PCM16")
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768


@contextmanager
def mlx_encode(model, mel, host_output):
    device, lengths = model.encoder(mx.array(mel[None, :, :]))
    mx.eval(device, lengths)
    mx.synchronize()
    if device.dtype != mx.float32 or device.shape[1] != int(lengths.item()):
        raise RuntimeError(f"Unexpected MLX output {device.shape}, {device.dtype}")
    # Both paths end with an owned contiguous host float32 result; native
    # encoder.encode() waits on Metal and copies from its arena before return.
    yield np.array(device[0], dtype=np.float32, order="C", copy=True) if host_output else device[0]


def transcribe(native, mlx_model, pcm, backend, config, mlx_decoder, capture=False):
    start = time.perf_counter_ns()
    # Equivalent to asr.zig pad(): 1.5 s minimum plus a 400 ms tail.
    padded = np.pad(pcm, (0, max(len(pcm), 24000) + 6400 - len(pcm)))
    with native.floats(native.lib.bench_mel, padded, config["frontend"]["mels"]) as mel:
        before_encoder = time.perf_counter_ns()
        own_decoder = backend == "mlx" and mlx_decoder == "mlx"
        encoder = (native.floats(native.lib.bench_encode, mel, config["encoder"]["d_model"])
                   if backend == "native" else mlx_encode(mlx_model, mel, host_output=not own_decoder))
        with encoder as hidden:
            after_encoder = time.perf_counter_ns()
            if own_decoder:
                ids = greedy_tokens(mlx_model, hidden[None, :, :])
                text = native.text(ids)
                mx.synchronize()
            else:
                ids, text = native.decode(hidden)
            end = time.perf_counter_ns()
            features = (mel.copy(), np.array(hidden, copy=True)) if capture else None
    row = {"total_ms": (end - start) / 1e6, "frontend_ms": (before_encoder - start) / 1e6,
           "encoder_ms": (after_encoder - before_encoder) / 1e6, "decoder_ms": (end - after_encoder) / 1e6}
    return row, ids, text, features


def summarize(rows):
    stats = {}
    for stage in ("total_ms", "frontend_ms", "encoder_ms", "decoder_ms"):
        nums = [r[stage] for r in rows]
        stats[stage] = dict(min=min(nums), p25=float(np.percentile(nums, 25)), median=statistics.median(nums),
                            p75=float(np.percentile(nums, 75)), max=max(nums))
    return stats


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--bridge", type=Path, required=True)
    args.add_argument("--checkpoint", type=Path, required=True)
    args.add_argument("--model-config", type=Path, required=True)
    args.add_argument("--warmups", type=int, default=3)
    args.add_argument("--mlx-decoder", choices=("shared", "mlx"), default="shared",
                      help="Use the shared native RNN-T decoder, or a matched token-only MLX greedy loop.")
    args.add_argument("--pairs", type=int, default=20)
    args.add_argument("--output", type=Path, required=True)
    args.add_argument("wavs", nargs="+", type=Path)
    a = args.parse_args()
    if a.pairs < 2 or a.pairs % 2 or a.warmups < 1:
        args.error("--pairs must be even and >=2; --warmups must be positive")
    if len({p.name for p in a.wavs}) != len(a.wavs):
        args.error("WAV base names must be unique")
    cfg = json.loads((a.checkpoint / "config.json").read_text())
    specs = {"system": platform.platform(), "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
             "mlx": version("mlx"), "parakeet_mlx": version("parakeet-mlx"), "python": platform.python_version(),
             "gguf_conversion_sha256": sha_file(a.checkpoint / "model.safetensors"),
             "checkpoint_config_sha256": sha_file(a.checkpoint / "config.json"), "mlx_model_config_sha256": sha_file(a.model_config),
             "bridge_sha256": sha_file(a.bridge), "weight_quantization": cfg["quantization"], "activation_dtype": "float32",
             "mlx_decoder": a.mlx_decoder, "batch": 1, "warmup_pairs": a.warmups, "measured_pairs": a.pairs, "samples": {}}
    pcm = {p.name: read_wav(p) for p in a.wavs}
    mx.set_default_device(mx.gpu)
    mlx_model = load_q8(a.checkpoint, a.model_config)
    if mlx_model.training:
        raise RuntimeError("MLX model must be in eval mode")
    native = Native(a.bridge, a.checkpoint)
    native.max_piece_bytes = max(len(v.encode()) for v in cfg["vocab"])
    try:
        for path in a.wavs:
            clip = pcm[path.name]
            left = transcribe(native, mlx_model, clip, "native", cfg, a.mlx_decoder, capture=True)
            right = transcribe(native, mlx_model, clip, "mlx", cfg, a.mlx_decoder, capture=True)
            mel0, enc0 = left[3]
            mel1, enc1 = right[3]
            if not np.array_equal(mel0, mel1) or enc0.shape != enc1.shape or left[1:3] != right[1:3]:
                raise RuntimeError(f"{path.name}: feature/frame/token/text mismatch; native {left[1:3]}, MLX {right[1:3]}")
            if not (np.isfinite(enc0).all() and np.isfinite(enc1).all()):
                raise RuntimeError(f"{path.name}: nonfinite values")
            if a.mlx_decoder == "mlx":
                # Independent validation: same encoder output through the original
                # parakeet-mlx greedy decoder including its confidence/timestamp path.
                aligned, _ = mlx_model.decode(mx.array(enc1[None, :, :]))
                if [tok.id for tok in aligned[0]] != left[1]:
                    raise RuntimeError(f"{path.name}: stock MLX greedy token IDs differ")
            diff = enc0 - enc1
            specs["samples"][path.name] = {
                "wav_sha256": sha_file(path), "pcm_samples": clip.size, "mel_sha256": hashlib.sha256(mel0.tobytes()).hexdigest(),
                "mel_shape": mel0.shape, "encoder_shape": enc0.shape, "encoder_reference_peak": float(np.max(np.abs(enc0))),
                "encoder_max_abs_error": float(np.max(np.abs(diff))), "encoder_rmse": float(np.sqrt(np.mean(diff**2))),
                "token_ids": left[1], "transcript": left[2], "trials": [],
            }
        for iteration in range(-a.warmups, a.pairs):
            order = list(pcm) if iteration % 2 == 0 else list(reversed(pcm))
            for name in order:
                sample = specs["samples"][name]
                backends = ("native", "mlx") if (iteration + list(pcm).index(name)) % 2 == 0 else ("mlx", "native")
                trial = {"pair": iteration + 1, "order": backends}
                for backend in backends:
                    row, ids, text, _ = transcribe(native, mlx_model, pcm[name], backend, cfg, a.mlx_decoder)
                    if ids != sample["token_ids"] or text != sample["transcript"]:
                        raise RuntimeError(f"{name}: transcript changed on {backend}")
                    trial[backend] = row
                if iteration >= 0:
                    sample["trials"].append(trial)
        for name, sample in specs["samples"].items():
            sample["summary"] = {b: summarize([it[b] for it in sample["trials"]]) for b in ("native", "mlx")}
            print(name, json.dumps(sample["summary"]), flush=True)
        a.output.write_text(json.dumps(specs, indent=2) + "\n")
    finally:
        native.close()


if __name__ == "__main__":
    main()
