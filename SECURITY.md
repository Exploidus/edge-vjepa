# Security Policy

## Status

`edge-vjepa` is a **research prototype**. Do not feed it untrusted checkpoints or episode files without
review.

## Scope

- Checkpoints are loaded with `torch.load(..., weights_only=True)` and validated for the expected keys
  and format version; `.npz` episodes are loaded with `allow_pickle=False` and every array is
  shape/dtype/range-checked (`ValueError` on anything else). The exported TorchScript planner is **not**
  safe to load from an untrusted source (TorchScript archives can execute code).
- Reports are welcome for crashes, memory blow-ups or code execution reachable through checkpoint
  loading, episode parsing or controller inputs.

## Reporting a Vulnerability

Please report privately via GitHub Security Advisories ("Report a vulnerability" on the Security tab)
or email `rahadbhuiya2021@gmail.com`. Do not open a public issue with exploit details before a fix is released.
