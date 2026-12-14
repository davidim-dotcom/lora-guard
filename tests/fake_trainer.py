"""A stand-in trainer for tests: prints a tqdm-like bar, saves a checkpoint
every 10 steps and resumes from it, and slows down after step `slow_at`
on its first run only (like VRAM spilling into system memory)."""
import os
import sys
import time

state, total, slow_at = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
crash = len(sys.argv) > 4 and sys.argv[4] == "crash"
fast, slowdown = 0.05, 0.6
start = int(open(state).read()) if os.path.exists(state) else 0
first_run = not os.path.exists(state + ".ran")
open(state + ".ran", "w").close()

for step in range(start + 1, total + 1):
    if crash and first_run and step > slow_at:
        print("\nRuntimeError: CUDA out of memory")
        sys.exit(1)
    dt = slowdown if (first_run and step > slow_at) else fast
    time.sleep(dt)
    sys.stdout.write(f"\rtrain: {step}/{total} [00:00<00:00, {dt:.2f}s/it, loss: 0.1]")
    sys.stdout.flush()
    if step % 10 == 0:
        with open(state, "w") as f:
            f.write(str(step))
        if step == 20:  # a sample-generation bar that is slow but must be ignored
            sys.stdout.write("\nGenerating Samples: 1/1 [00:02<00:00, 9.00s/it]\n")
            sys.stdout.flush()
open(state + ".done", "w").close()
print("\ndone")
