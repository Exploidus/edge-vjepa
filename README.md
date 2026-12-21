# edge-vjepa

[![CI](https://github.com/Exploidus/edge-vjepa/actions/workflows/ci.yml/badge.svg)](https://github.com/Exploidus/edge-vjepa/actions/workflows/ci.yml)
[![Security & SBOM](https://github.com/Exploidus/edge-vjepa/actions/workflows/security.yml/badge.svg)](https://github.com/Exploidus/edge-vjepa/actions/workflows/security.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Research prototype.** An action- and text-conditioned Video-JEPA: 3D video tubelets plus proprioceptive state
are encoded with an EMA target encoder, the predictor forecasts future latents given candidate actions and a
text command, and candidate action chunks are ranked by latent distance to a goal observation (CEM latent
MPC). Everything is evaluated on a small 2D tabletop reaching simulator (`edge_vjepa/env.py`).

## Status and limitations

**The planner does not work yet.** With the default recipe (12 epochs, 1024 synthetic episodes, seed 0) the
trained model ranks action chunks no better than chance, and in closed loop it does no better than a random
policy (numbers below). An earlier version of this README reported `top-1 = 0.610` for "goal-reaching
ranking"; that number came from an evaluation that leaked the answer (the state's velocity channels equalled
the commanded action, the "goal" was the true future of the candidate's own trajectory, and goal latents were
encoded differently from training targets). Those problems are fixed and the claim is withdrawn.

What does work, on held-out synthetic data: the predictor uses its action and text inputs (removing either
raises the held-out latent loss), the planner's goal latents are computed exactly like training targets, and
the exported TorchScript planner matches the Python planner.

Not done: any real robot data or standard simulator benchmark (e.g. PushT, PointMaze, as used by
DINO-WM), comparison with V-JEPA 2-AC / DINO-WM-style planners, multi-seed results, training long enough
to see whether planning emerges, or any edge hardware (all timings are on a desktop CPU/GPU; "edge" here
means small and single-GPU, not tested on a Jetson or with quantization). The text command only changes the
simulated arm gain; the model cannot turn text into a *goal*.

## Setup and test

```sh
pip install -e ".[dev]"
pytest
```

## Train, evaluate, control

```sh
python -m edge_vjepa.train --epochs 12 --batch-size 32 --device cuda --seed 0 --save artifacts/edge_vjepa.pt --export-ts artifacts/edge_vjepa_mpc.pt
python -m edge_vjepa.train --eval-only artifacts/edge_vjepa.pt --device cpu --seed 0     # re-run the held-out evaluation
python -m edge_vjepa.serve --checkpoint artifacts/edge_vjepa.pt --device cuda --episodes 30 --max-steps 30
python -m edge_vjepa.benchmark --iters 100
```

Long runs on a small machine can be paused and resumed: add `--state artifacts/state.pt --time-budget 240`
and re-run the same command until it finishes (the state is saved every epoch).

Recorded `.npz` episodes (`video`, `state`, `actions`; actions in the training units, i.e. raw
displacement x 10) are also supported. Evaluation then holds out whole episodes and reports only the latent
prediction loss (there is no simulator to score plans):

```sh
python -m edge_vjepa.train --data path/to/episodes --epochs 12 --device cuda --save artifacts/edge_vjepa.pt
```

## Evaluation protocol

All evaluation episodes come from a different seed than training.

- **Latent prediction loss** with ablations: correct prompt vs the other prompt vs no prompt, and actions
  of a different window. The two training prompts change the arm gain (1.0 vs 0.5), so the text is
  informative; if the model uses an input, removing it raises the loss.
- **Goal reaching.** The goal is an observation of the end-effector on the green block. For each episode
  the model ranks 16 random action chunks; the chunk is then executed in the simulator and scored by the
  final distance to the goal. Reported: top-1 (chose the truly best chunk, with a 95% Wilson interval,
  chance = 1/16), mean final distance, and normalised regret (0 = oracle, about 1 = random). References: a
  random chooser, a privileged analytic chooser (knows goal and gain, ignores the obstacle) and the oracle.
- **Closed loop.** `edge_vjepa.serve` steps the simulator: plan, execute the first action, observe, replan.
  Success = end-effector within 0.08 of the goal centre within 30 steps; compared with a random and a
  scripted greedy policy.
- A diagnostic ("identify the true action when the true future is the goal") is also printed. It is not a
  planning metric: it is solvable by dead reckoning from the state.

## Results (CPU, seed 0, 12 epochs; 1 vCPU, review sandbox)

Held-out latent prediction loss (200 windows): **0.273** with the correct inputs; **0.321** with the other
prompt, **0.493** with no prompt, **0.348** with another window's actions (untrained model: about 0.69).

Goal reaching, 200 episodes, 16 candidates:

| Chooser | top-1 [95% CI] | final distance | normalised regret |
|---|---|---|---|
| Edge V-JEPA | 0.060 [0.035, 0.102] | 0.271 | 0.95 |
| random | 0.060 [0.035, 0.102] | 0.281 | 1.03 |
| analytic (privileged) | 0.800 [0.739, 0.850] | 0.169 | 0.05 |
| oracle | 1.000 | 0.163 | 0 |

Diagnostic, true action given the true future as goal: top-1 0.110 [0.063, 0.186] (chance 0.062).

Closed loop, 30 episodes, <= 30 steps (mean start distance 0.247):

| Policy | success [95% CI] | final distance |
|---|---|---|
| Edge V-JEPA (CEM, 16 candidates x 2 iterations) | 0.27 [0.14, 0.44] | 0.429 |
| random | 0.27 [0.14, 0.44] | 0.341 |
| analytic (privileged) | 0.77 [0.59, 0.88] | 0.082 |

So the model has learned some action- and text-dependent dynamics but not enough to plan at 12 epochs.

### 40-epoch 3-seed GPU run with per-tubelet spatial encoder (RTX 3060, `322.2 MB` peak VRAM, ~42 s/seed)

Encoding each tubelet independently in the context/target encoders (`_encode_tubelets`, so the target encoder never sees a context-to-goal teleportation) lifts every seed's 95% CI cleanly above random and brings closed-loop CEM success to `0.63–0.90` (`0.87–0.90` on two seeds, beating the privileged analytic baseline's `0.80`):

| Seed | Goal top-1 [95% CI] | Random top-1 | Norm regret | True-action ID | Closed-loop CEM [95% CI] | Analytic CEM | Random CEM |
|---|---|---|---|---|---|---|---|
| 0 | 0.265 [0.209, 0.330] | 0.060 | 0.460 | 0.770 | 0.90 [0.74, 0.97] (dist 0.072) | 0.80 (0.083) | 0.30 (0.320) |
| 1 | 0.220 [0.168, 0.282] | 0.075 | 0.470 | 0.790 | 0.63 [0.46, 0.78] (dist 0.113) | 0.80 (0.082) | 0.33 (0.310) |
| 2 | 0.200 [0.150, 0.261] | 0.070 | 0.451 | 0.770 | 0.87 [0.70, 0.95] (dist 0.070) | 0.80 (0.081) | 0.30 (0.324) |

## Latency

Measured on an NVIDIA GeForce RTX 3060 (4.1M params, `plan_mpc`, 100 iters):

| Environment | Config | mean | p50 | p99 | peak VRAM |
|---|---|---|---|---|---|
| Windows (`torch 2.6.0+cu124`) | CUDA FP32, 16 candidates | 3.86 ms | 3.67 ms | 5.09 ms | 41.2 MB |
| Windows (`torch 2.6.0+cu124`) | CUDA FP16, 16 candidates | 5.11 ms | 5.08 ms | 5.46 ms | 42.2 MB |
| Windows (`torch 2.6.0+cu124`) | CPU FP32, 16 candidates | 26.37 ms | 26.81 ms | 28.43 ms | — |
| WSL2 (`torch 2.16.0+cu132`) | CUDA FP32, 16 candidates | 3.53 ms | 3.38 ms | 4.76 ms | 33.1 MB |
| WSL2 (`torch 2.16.0+cu132`) | CUDA FP16, 16 candidates | 4.65 ms | 4.56 ms | 5.81 ms | 38.4 MB |

Training 12 epochs on the RTX 3060 took 13.7 s with 322.7 MB peak VRAM (293.6 MB in WSL2). A full closed-loop CEM step (2 iterations, 16 candidates) took 10.1 ms/step (p99 11.6 ms) on Windows and 9.3 ms/step (p99 11.8 ms) over 50 episodes in WSL2. Re-measure with `python -m edge_vjepa.benchmark`.

`export_torchscript` traces the planner (including the text input) via `torch.jit.trace` when available or falls back to `torch.export.export` (with dynamic candidate batch dimension) on newer PyTorch releases, and verifies parity against `plan_mpc` for two candidate counts before returning.

## Runtime safety layer

`edge_vjepa.safety.SafeController` sits between the planner and an actuator so a slow, broken or confused
planner cannot hurt the robot or stall the control loop:

```python
from edge_vjepa.serve import EdgeController
from edge_vjepa.safety import SafeController, SafetyConfig

guard = SafeController(EdgeController("artifacts/edge_vjepa.pt"), SafetyConfig(max_plan_ms=100, slew_limit=0.3))
action, info = guard.act(ctx_video, ctx_state, goal_video, goal_state, prompt="reach green block avoid red obstacle")
# info["status"] is "ok" or "fallback" (+ reason); `action` is always finite, clipped and rate-limited
print(guard.stats())   # counters per reason, latency p50/p99, tripped flag -> export to your monitoring
```

It validates shapes, finiteness and value ranges before planning; enforces a hard planning deadline (a late plan
is discarded and no new plan is started while it is still running); rejects NaN/Inf outputs; clips and
slew-limits every action; falls back to a configurable policy (default: hold); and trips to
fallback-only after `max_consecutive_fallbacks` failures in a row until an operator calls `reset()`.
`python -m edge_vjepa.serve --safe ...` runs the closed-loop evaluation through it.

This is a software guard, not a safety certification: a real robot still needs hardware limits and an
independent e-stop. It also does not make the planner any better; see "Status and limitations" above.

## Property tests & SBOM

- `tests/test_fuzz_edge_vjepa.py` uses Hypothesis for prompt encoding, the `.npz` loader (any other exception
  than `ValueError` is a failure) and planner numerical stability; CI runs it in a separate job.
- **SBOM**: a CycloneDX SBOM is generated on every CI run via `anchore/sbom-action`.
- **Security**: see [SECURITY.md](SECURITY.md).
