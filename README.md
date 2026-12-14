# lora-guard

**A small watchdog for LoRA training on a personal GPU** (8 GB to 32 GB).
It notices when a run quietly slows to a crawl, stops it, frees the GPU, and restarts it from the last checkpoint — so an overnight run still finishes by morning.

[한국어 설명은 README.ko.md](README.ko.md)

---

## The problem

On a home PC the GPU is shared. You train a LoRA on a 12–16 GB card, the trainer uses ~95% of VRAM, and everything is fine — until a browser tab, a video, or an image-generation UI left open grabs a little memory.

On Windows, the NVIDIA driver does not crash when VRAM runs out. It quietly spills into **shared system memory** instead, and training keeps going 10–25× slower. Nothing in the log says "error". You wake up and the run is 20% done.

What we measured on an RTX 5060 Ti 16 GB (Qwen-Image LoRA, ai-toolkit, 15.5 GB used):

| | seconds per step |
|---|---|
| normal | ~5–9 s |
| after VRAM spilled | 40–131 s |

Restarting fixes it: the new process gets clean VRAM. lora-guard does that restart for you.

## What it does

1. Runs your training command and writes its output to a log.
2. Reads the progress bar (`123/2000 [..., 4.5s/it]` or `it/s`) every 30 s.
3. Learns your normal speed from the first steps. No magic numbers per GPU.
4. If steps stay **3× slower than normal for 5 minutes**, it stops the run (whole process tree) and starts it again. Your trainer continues from its last saved checkpoint.
5. Optionally stops other GPU-hungry processes (e.g. ComfyUI) before every start.
6. Writes VRAM usage and GPU processes to the log at each start and slowdown, so you can see who took the memory.

It ignores sample-image generation bars (those are slow by design), and it can also restart after a crash such as `CUDA out of memory`.

Standard-library Python only. Windows and Linux.

## Requirements

- Python 3.9+
- An NVIDIA GPU with `nvidia-smi` (only for the VRAM report; the watchdog works without it).
- **Your trainer must resume when you run the same command again.** That is what makes a restart cheap:
  - **ai-toolkit (ostris):** resumes on its own from the latest save in the same `training_folder` and `name`. Tested.
  - **kohya sd-scripts:** use `--save_state`, and point `--resume` at the newest state folder (a 3-line wrapper script does this).
  - **Others:** turn on "save checkpoints every N steps" plus "continue from last checkpoint".

  Save often — every 100–200 steps. A restart loses at most one save interval.

## Quick start

```bash
# ai-toolkit
python lora_guard.py --log train.log --cwd /path/to/ai-toolkit -- python run.py config/my_lora.yaml

# also stop a ComfyUI server before each (re)start, give up after 6 hours,
# and check that the final LoRA exists
python lora_guard.py --log train.log --cwd /path/to/ai-toolkit \
  --kill-before "main.py.*--port 8188" \
  --time-limit 360 \
  --expect /path/to/output/my_lora/my_lora.safetensors \
  -- python run.py config/my_lora.yaml
```

From Python:

```python
from lora_guard import run_guarded
rc = run_guarded(["python", "run.py", "config/my_lora.yaml"],
                 log="train.log", cwd="/path/to/ai-toolkit",
                 kill_before=["main.py.*--port 8188"], time_limit_min=360)
```

Exit codes: `0` done · trainer's own code if it failed · `3` still slow after all retries · `4` time limit.

## Options

| option | default | meaning |
|---|---|---|
| `--slow-factor` | 3 | "slow" = this many times the normal speed |
| `--slow SEC` | auto | fixed limit in seconds per step, instead of learning it |
| `--warmup-steps` | 10 | steps skipped before measuring normal speed (first steps are always slower) |
| `--patience` | 300 | seconds a slowdown must last before a restart |
| `--retries` | 3 | max restarts |
| `--retry-on-crash` | off | also restart when the trainer exits with an error |
| `--kill-before REGEX` | – | stop processes whose command line matches, before every start (repeatable) |
| `--time-limit MIN` | – | stop everything after this many minutes |
| `--expect FILE` | – | success only if this file exists at the end |
| `--check-every` | 30 | seconds between log checks |
| `--ignore REGEX` | sample bars | progress bars that are not training steps |

## Tips for 8–16 GB cards

- **The slowdown starts when you are near the limit.** If training uses more than ~90% of VRAM, anything else on the GPU can tip it over. Close image-generation UIs, and prefer a browser with hardware acceleration off during long runs.
- **Prefer a crash to a crawl (Windows).** In the NVIDIA Control Panel → *Manage 3D settings* → **CUDA – Sysmem Fallback Policy**, set *Prefer No Sysmem Fallback* for your Python. Then a spill becomes an out-of-memory error instead of a silent 20× slowdown, and `--retry-on-crash` restarts it.
- **Give it headroom.** Gradient checkpointing, 8-bit/low-VRAM options, a smaller batch or resolution, and caching latents and text embeddings to disk all lower peak VRAM.
- **Queue runs, don't overlap them.** Two trainers, or a trainer plus ComfyUI, on one 16 GB card is exactly the situation this tool exists for.

## Bigger cards (24-32 GB)

With an SDXL or SD1.5 LoRA you will rarely fill a 24-32 GB card, and the watchdog will simply never fire. It matters again when you use the extra memory:

- **Large models at full precision.** Flux, Qwen-Image or video models (Wan, HunyuanVideo) in bf16 at high resolution can fill 24-32 GB just as an SDXL run fills 12 GB. Many people turn quantization and low-VRAM options off because they have the room, and that leaves no headroom.
- **Video LoRAs with offloading (block swap).** These move part of the model to system RAM on purpose, so a slow step is normal. lora-guard learns that slower speed as "normal" and only reacts when it gets several times worse than that, for example when system RAM runs out too.
- **Doing several things at once.** A big card invites training while ComfyUI, a local LLM or a game also runs. Each one alone fits; together they spill.
- **Long runs.** At 10+ hours, `--retry-on-crash`, `--time-limit` and `--expect` are useful on any card: one crash at hour 3 should not waste the night.

## Tests

```bash
python tests/test_guard.py
```

A fake trainer slows down halfway on its first run. The test checks that lora-guard restarts it exactly once and the run completes. A second test does the same with a crash.

## License

MIT
