# Mote

A small inference engine for one model, [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), on Apple Silicon. It opens as a coding agent in your terminal, or serves an OpenAI-compatible API.

Overnight, experiment, not for production use. Use [MLX-Serve](https://mlxserve.com) for real things.

```sh
brew tap ddalcu/mote https://github.com/ddalcu/mote
brew trust ddalcu/mote
brew install mote
mote
```

Or from source: `./build.sh release && ./mote`.

- Zig and Metal on system frameworks only: no MLX, no llama.cpp, no Python.
- Reads every GGUF quant unsloth ships, IQ1 to BF16, straight from the file. Blocks are decoded inside the Metal kernels.
- MTP speculative decoding, images, a prefix cache, tool calls and reasoning.
- About 6,000 lines of Zig and 2,900 of Metal, plus generated tables. A debug build takes a second.

## Requirements

- An Apple Silicon Mac on macOS 26 or later
- To build from source, nothing more: `build.sh` downloads Zig 0.17.1 into `.zig-toolchain/` the first time

Developed on an M5 Ultra and checked on an M4 Max and a 16 GB M4 Mac mini. M1 to M3 take the same code path as the M4 but have not been run end to end.

## Models

Run `mote` with no arguments and it looks for a Qwen4-35B-A3B pack in:

- `~/.mote/models`, `~/.mlx-serve/models`
- the Hugging Face cache and LM Studio's folders

It takes the largest pack that fits in memory. If there is none, it lists unsloth's 23 packs and ISTA-DASLab's 4 GSQ-RCO ones, marks which fit this Mac, and downloads the one you pick into `~/.mote/models` together with the vision tower. A download that stops picks up where it left off on the next run.

To try another pack, name it, or its first file:

```sh
mote models                  # every pack: which this Mac has, which fit; pick one to download
mote UD-IQ2_XXS              # that pack, downloaded first if this Mac does not have it
mote ~/models/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
```

## Agent

`mote` starts a coding agent in the current directory. It has four tools: `read`, `write`, `edit` and `bash`. Commands run without asking, so start it where that is fine.

| Key | Does |
|---|---|
| Enter | send the message |
| Ctrl-J, Alt-Enter | break the line (pasted line breaks are kept) |
| Ctrl-A, Ctrl-E, arrows | move in the message |
| Ctrl-W, Ctrl-U | delete a word, delete to the start |
| Ctrl-C | stop a reply or a running command; clear the box |
| Ctrl-D | quit |

The border of the input box shows the pack, the tokens used of the context, the prefill rate and the reply's tokens a second, live while it comes. With stdin piped in, each line is a message and there is no box.

`/compact` replaces the conversation with the model's summary of it. A conversation past three quarters of the context is summarized on its own before the next reply, so a long session keeps going.

## Server

```sh
./mote --no-agent --port 8080
```

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | streaming or not, tools, `reasoning_effort`, `logprobs`, `stop`, `seed`, images as base64 data URLs |
| `GET /v1/models` | the loaded model |
| `GET /health` | |

One reply is generated at a time; other requests wait their turn.

## Options

| Option | |
|---|---|
| `--ctx N` | context in tokens; by default as many as the memory holds, 131072 at most |
| `--no-mtp` | no speculative decoding |
| `--no-vision` | do not load the vision tower: text only, and its 0.9 GB goes to context |
| `--mmproj <file>` | the vision tower, when it is not beside the model or one directory up |
| `--no-agent` | serve the API instead of the agent |
| `--port N` | the API's port, 8080 by default |

## Memory

The GPU holds the pack's first shard. The second shard, the n-gram table, is read from disk as it is needed. A conversation takes about 26 KB of GPU memory a token of context: 3.4 GB at 131072. Without `--ctx`, mote fits the context to what is left of 80% of the GPU's working set after the weights, the vision tower, a prefill chunk and the conversations it keeps (the agent one, the server four), 131072 tokens at most. On a Mac with less memory the prompt is prefilled in shorter chunks (down to 512 tokens, 8192 where memory allows), which trades some prefill speed for memory.

On a 16 GB M4 with UD-IQ1_S, the agent gets 51K tokens of context (86K with `--no-vision`; filled to 75K, it still decodes at 36 tok/s), and the server, with its four conversations, 5K each (13K with `--no-vision`).

## Performance

Q8_0 on an M5 Ultra, measured with llmprobe (median of three runs):

| | |
|---|---|
| Decode | 186 tok/s (141 without MTP) |
| Prefill, 10.4K-token prompt | 9,900 to 10,200 tok/s |
| First token, short prompt | 72 ms |
| First token, the same 10.6K-token prompt again | 11 ms |
| First token, 640×480 image | 0.15 s |
| First token, 1536×1536 image | 0.79 s |

UD-IQ2_XXS on an M4 Max decodes at 115 to 128 tok/s (92 without MTP) and prefills at about 1,800 tok/s.

UD-IQ1_S on a 16 GB M4 Mac mini decodes at 43 tok/s (36 without MTP), prefills a 517-token prompt at about 300 tok/s and a 4.3K one at 390 to 400, with the first token of a short prompt in 0.38 s. llama.cpp on the same pack: 34.6 tok/s, 314 and 305 tok/s, 0.37 s.

## Tests

```sh
./build.sh test                 # every quant type on the GPU against the CPU reference
tests/api.sh <model.gguf>       # tokenizer, chat template, the API end to end, an agent task
tests/model.sh <model.gguf>     # logits against mlx-serve on the same file; the vision tower against transformers
tests/bench.sh <model.gguf>     # llmprobe's benchmark
```

`MOTE_TEST_GGUF=<model.gguf>` adds rows sampled from a real pack to the first. The last two need [mlx-serve](https://github.com/ddalcu/mlx-serve) and llmprobe. `MOTE_PROFILE=1` prints GPU time per kernel.

## Layout

```
src/       the engine, the API, the agent and its terminal box
kernels/   Metal sources, compiled when mote starts (it reads them from beside the binary)
tests/     the four scripts above and their fixtures
```

## Releases

Pushing a tag `vX.Y.Z` builds mote on GitHub Actions, attaches `mote-macos-arm64.tar.gz` to a release, and points `Formula/mote.rb` at it (`.github/workflows/release.yml`).

## License

MIT, see [LICENSE](LICENSE). Third-party work keeps its own license: [NOTICE](NOTICE) lists it, and [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0) has the Apache text.
