# The language engine as a Zig module

`nano run MODEL "prompt"` for an app: the package exports a `nano` module (`src/mega/api.zig`) beside the `parakeet` one. A checkpoint folder in, a reply out; greedy decoding, so the same reply every time.

```zig
// build.zig
const nano = b.dependency("nanoattention", .{ .target = target, .optimize = .ReleaseFast }).module("nano");
exe.root_module.addImport("nano", nano);
```

```zig
const nano = @import("nano");

const model = try nano.Model.load(gpa, "/path/to/LFM3-1.7B-MLX-4bit", .{});
defer model.deinit();

// One question.
const answer = try model.generate(gpa, "Answer in one sentence.", "Why is the sky blue?", .{ .max_tokens = 64 });
defer gpa.free(answer);

// Or a conversation: earlier assistant turns work as examples of how to answer.
const reply = try model.reply(gpa, &.{
    .{ .role = .system, .content = "Rewrite the text in capitals." },
    .{ .role = .user, .content = "hello" },
    .{ .role = .assistant, .content = "HELLO" },
    .{ .role = .user, .content = "good morning" },
}, .{ .max_tokens = 32 });
defer gpa.free(reply);
```

- **`Options`** (`load`): `context` (2048 tokens of prompt and reply together), `batch` (256: the engine's scratch is this many rows, about 0.7 MB each for LFM3), `gate` (the `d2_gate` knob; off, so the GPU is left alone between tokens for whatever else the app runs on it).
- **`Limits`** (`generate`, `reply`): `max_tokens`; `until`, a string that ends the reply once it appears (it stays in the reply), for a format the model would otherwise repeat; `stop`, a flag another thread sets.
- **Prompts that start alike are read once.** The model keeps the tokens its state holds; the next prompt is read only from where it differs (a fixed system message and examples cost their prefill once). Replies do not depend on it.
- **One model at a time, on one thread, loaded and freed on that same thread**, and not the main thread: the Metal bridge keeps an autorelease pool from `load` to `deinit`.
- **Both modules in one program** share the Metal bridge: it is compiled once, into the `weights` module both import.
- The build needs Zig and the macOS SDK only. The Lean proofs are checked when the `nano` and `flint` executables are built, not for this module.

`zig build test-api` runs its tests; with `NANO_TEST_MODEL=/path/to/checkpoint` they load a real model.

Measured on an M4 Pro with LFM3-1.7B-MLX-4bit: load 0.2 to 1.3 s (the second figure with a cold file cache), prefill about 350 tokens a second at batch 256, decode about 120 tokens a second ungated. A 230-token fixed prefix with a 20 to 60 token question and reply takes 0.1 to 0.4 s once the prefix has been read.
