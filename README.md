# edge-vjepa

Action- and language-conditioned Video-JEPA for single-GPU robotics and physical AI. Encodes `3D` video tubelets plus proprioceptive state with an EMA target encoder, predicts future latent states conditioned on candidate actions and text commands, and ranks trajectories via batched latent MPC.

## Setup and test

```sh
pip install -e ".[dev]"
pytest
```

## Train and benchmark

```sh
python -m edge_vjepa.train --epochs 12 --batch-size 32 --device cuda --save artifacts/edge_vjepa.pt --export-ts artifacts/edge_vjepa_mpc.pt
python -m edge_vjepa.serve --checkpoint artifacts/edge_vjepa.pt --device cuda --steps 50 --prompt "reach green block avoid red obstacle"
python -m edge_vjepa.benchmark --iters 100
```

Retrain on recorded `.npz` episodes (`video`, `state`, `actions`):

```sh
python -m edge_vjepa.train --data path/to/episodes --epochs 12 --device cuda --save artifacts/edge_vjepa.pt
```

## Numbers (RTX 3060 12 GB)

- Training (12 epochs, FP16, `batch_size=32`): `14.4s`, `322.7 MB` peak VRAM
- MPC goal-reaching ranking (`16` candidates): `top-1 = 0.610`, `top-3 = 0.820` (`random = 0.062`)
- Closed-loop CEM controller (`cuda`, `50` steps): `8.81 ms/step` (`113.5 Hz`)
- Inference MPC (`candidates=1`, CUDA FP32): `2.82 ms/step` (`354.0 Hz`), `26.3 MB` peak VRAM
- Inference MPC (`candidates=16`, CUDA FP16): `5.10 ms/step` (`196.2 Hz`), `42.1 MB` peak VRAM
- Inference MPC (`candidates=1`, CPU FP32): `7.57 ms/step` (`132.1 Hz`)
