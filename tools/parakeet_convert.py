#!/usr/bin/env python3
"""Re-container a transcribe.cpp Parakeet GGUF as a nanoattention checkpoint.

    python3 tools/parakeet_convert.py parakeet-unified-en-0.6b-Q8_0.gguf OUT_DIR

Writes OUT_DIR/config.json (model_type "parakeet": the encoder, predictor,
joint and frontend numbers, and the vocabulary) and OUT_DIR/model.safetensors.
No value changes:

  * F32 and F16 tensors are copied byte for byte.
  * A Q8_0 tensor (blocks of 32: an f16 scale d and 32 int8 q, value d*q)
    becomes the MLX affine 8-bit triple the engine's weight store binds:
    `X.weight` u8 codes (q + 128), `X.scales` f16 (d) and `X.biases` f16
    (-128*d), group size 32, so scale*code + bias == d*q exactly.

Shapes are written row-major (the PyTorch order; GGUF lists them reversed),
with singleton kernel axes dropped: a pointwise Conv1d is [out, in], a
depthwise one [channels, taps]. The weights keep their upstream licence
(config.json "license"); this script only changes the container.

Needs numpy; reads the GGUF through one mmap and writes tensors in turn.
"""
import json
import mmap
import struct
import sys

import numpy as np

SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
F32, F16, Q8_0 = 0, 1, 8
GROUP = 32


class Reader:
    def __init__(self, buf):
        self.buf, self.at = buf, 0

    def unpack(self, fmt):
        (v,) = struct.unpack_from(fmt, self.buf, self.at)
        self.at += struct.calcsize(fmt)
        return v

    def string(self):
        n = self.unpack("<Q")
        s = bytes(self.buf[self.at:self.at + n]).decode("utf-8")
        self.at += n
        return s

    def value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            elem, count = self.unpack("<I"), self.unpack("<Q")
            return [self.value(elem) for _ in range(count)]
        return self.unpack(SCALARS[t])


def read_gguf(buf):
    r = Reader(buf)
    if bytes(buf[:4]) != b"GGUF":
        sys.exit("not a GGUF file")
    r.at = 4
    version, n_tensors, n_kv = r.unpack("<I"), r.unpack("<Q"), r.unpack("<Q")
    if version not in (2, 3):
        sys.exit(f"GGUF version {version} is not supported")
    kv = {}
    for _ in range(n_kv):
        key = r.string()
        kv[key] = r.value(r.unpack("<I"))
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        dims = [r.unpack("<Q") for _ in range(r.unpack("<I"))]
        tensors.append((name, dims, r.unpack("<I"), r.unpack("<Q")))
    align = kv.get("general.alignment", 32)
    start = (r.at + align - 1) // align * align
    return kv, tensors, start


def rename(name):
    """The checkpoint's name for a GGUF tensor: quantized matrices end in .weight."""
    for old, new in ((".Wx", ".wx.weight"), (".Wh", ".wh.weight")):
        if name.endswith(old):
            return name[: -len(old)] + new
    return name


def shape_of(name, dims):
    shape = list(reversed(dims))
    if ".conv.pointwise" in name and name.endswith(".weight"):
        return shape[:2]  # [out, in, 1] -> [out, in]
    if ".conv.depthwise.weight" in name:
        return [shape[0], shape[2]]  # [channels, 1, taps] -> [channels, taps]
    return shape


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out_dir = sys.argv[1], sys.argv[2]
    import os

    os.makedirs(out_dir, exist_ok=True)
    with open(src, "rb") as f:
        buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    kv, tensors, start = read_gguf(buf)
    if kv.get("general.architecture") != "parakeet":
        sys.exit(f"architecture {kv.get('general.architecture')!r} is not parakeet")
    head = kv.get("stt.parakeet.head_kind")
    if head != "rnnt":
        sys.exit(f"head kind {head!r}: only the RNN-T head is implemented")

    # (name, dtype, shape, producer of bytes)
    entries = []
    for name, dims, kind, offset in sorted(tensors, key=lambda t: t[3]):
        count = int(np.prod(dims)) if dims else 1
        at = start + offset
        out = rename(name)
        shape = shape_of(name, dims)
        if kind == F32:
            entries.append((out, "F32", shape, (at, count * 4, None)))
        elif kind == F16:
            entries.append((out, "F16", shape, (at, count * 2, None)))
        elif kind == Q8_0:
            if not out.endswith(".weight") or len(dims) != 2 or dims[0] % GROUP:
                sys.exit(f"{name}: a Q8_0 tensor this converter cannot place")
            cols, rows = dims
            size = count // GROUP * (2 + GROUP)
            prefix = out[: -len(".weight")]
            entries.append((out, "U8", [rows, cols], (at, size, "codes")))
            entries.append((prefix + ".scales", "F16", [rows, cols // GROUP], (at, size, "scales")))
            entries.append((prefix + ".biases", "F16", [rows, cols // GROUP], (at, size, "biases")))
        else:
            sys.exit(f"{name}: ggml type {kind} is not handled")

    sizes = {"F32": 4, "F16": 2, "U8": 1}
    header, at = {}, 0
    for name, dtype, shape, _ in entries:
        n = int(np.prod(shape)) * sizes[dtype]
        if n % 4:
            sys.exit(f"{name}: {n} bytes would leave the next tensor off a word boundary")
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + n]}
        at += n
    header["__metadata__"] = {"format": "pt", "source": kv.get("general.repo_url", ""), "converter": "nanoattention tools/parakeet_convert.py"}
    text = json.dumps(header, separators=(",", ":")).encode()
    # The data section starts on a 64-byte boundary: every tensor is then word aligned.
    text += b" " * ((-(8 + len(text))) % 64)

    block = np.dtype([("d", "<f2"), ("q", "i1", (GROUP,))])
    with open(os.path.join(out_dir, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for name, dtype, shape, (src_at, size, part) in entries:
            raw = buf[src_at:src_at + size]
            if part is None:
                f.write(raw)
                continue
            blocks = np.frombuffer(raw, dtype=block)
            if part == "codes":
                f.write((blocks["q"].astype(np.int16) + 128).astype(np.uint8).tobytes())
            elif part == "scales":
                f.write(blocks["d"].tobytes())
            else:
                bias = (blocks["d"].astype(np.float32) * -128.0).astype("<f2")
                if not np.array_equal(bias.astype(np.float32), blocks["d"].astype(np.float32) * -128.0):
                    sys.exit(f"{name}: -128*scale is not exact in f16")
                f.write(bias.tobytes())

    def k(name, default=None):
        return kv.get(name, default)

    config = {
        "model_type": "parakeet",
        "variant": k("stt.variant", ""),
        "name": k("general.name", ""),
        "license": k("general.license.name", k("general.license", "")),
        "license_link": k("general.license.link", ""),
        "source": k("general.repo_url", ""),
        "head": head,
        "quantization": {"bits": 8, "group_size": GROUP},
        "encoder": {
            "layers": k("stt.parakeet.encoder.n_layers"),
            "d_model": k("stt.parakeet.encoder.d_model"),
            "heads": k("stt.parakeet.encoder.n_heads"),
            "d_ff": k("stt.parakeet.encoder.d_ff"),
            "conv_kernel": k("stt.parakeet.encoder.conv_kernel"),
            "subsampling_factor": k("stt.parakeet.encoder.subsampling_factor"),
            "subsampling_channels": k("stt.parakeet.encoder.subsampling_channels"),
            "xscaling": k("stt.parakeet.encoder.xscaling"),
            "use_bias": k("stt.parakeet.encoder.use_bias"),
            "conv_norm_type": k("stt.parakeet.encoder.conv_norm_type"),
            "conv_context_left": k("stt.parakeet.encoder.conv_context_left"),
            "conv_context_right": k("stt.parakeet.encoder.conv_context_right"),
            "att_context_left": k("stt.parakeet.encoder.att_context_left"),
            "att_context_right": k("stt.parakeet.encoder.att_context_right"),
        },
        "predictor": {
            "hidden": k("stt.parakeet.predictor.hidden"),
            "layers": k("stt.parakeet.predictor.n_layers"),
            "vocab": k("stt.parakeet.predictor.vocab"),
        },
        "joint": {
            "hidden": k("stt.parakeet.joint.hidden"),
            "activation": k("stt.parakeet.joint.activation"),
            "extra_outputs": k("stt.parakeet.joint.num_extra_outputs", 0),
        },
        "frontend": {
            "type": k("stt.frontend.type"),
            "sample_rate": k("stt.frontend.sample_rate"),
            "mels": k("stt.frontend.num_mels"),
            "n_fft": k("stt.frontend.n_fft"),
            "win_length": k("stt.frontend.win_length"),
            "hop_length": k("stt.frontend.hop_length"),
            "window": k("stt.frontend.window"),
            "normalize": k("stt.frontend.normalize"),
            "pre_emphasis": round(float(k("stt.frontend.pre_emphasis", 0.97)), 6),
            "f_min": k("stt.frontend.f_min", 0.0),
            "f_max": k("stt.frontend.f_max", 8000.0),
        },
        "blank_id": k("tokenizer.ggml.blank_token_id"),
        "unknown_id": k("tokenizer.ggml.unknown_token_id"),
        "vocab": k("tokenizer.ggml.tokens"),
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps({"tensors": len(entries), "bytes": at, "vocab": len(config["vocab"]), "out": out_dir}))


if __name__ == "__main__":
    main()
