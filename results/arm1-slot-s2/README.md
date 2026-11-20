# Arm 1, slot-embedding model, seed 2

> **Superseded: not the arm 1 baseline.** This run uses the old slot-embedding model (`"pointer": false`,
> from before PR #4). The arm 1 baseline for every comparison in the belief study and later is
> [`arm1-ptr-s0`](../arm1-ptr-s0/README.md) / `arm1-ptr-s1` / `arm1-ptr-s2`. Every newer arm uses the pointer model,
> so playing one against this run measures the pointer change (the pointer arm 1 beats it 62%), not the arm.
> Renamed from `arm1-sN` on 2026-11-20; `config.json` still records the original run name.

Files: `final.pt` (weights after iteration 2000), `metrics.jsonl`, `config.json`, `pool/`.
