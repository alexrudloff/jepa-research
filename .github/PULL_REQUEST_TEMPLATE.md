## Contribution Type
- [ ] Experiment result card (`results/*.json`) from `experiments/queue.json`
- [ ] New architecture / loss / efficiency improvement (`jepa_lm/` or audio/image module)
- [ ] New evaluation / diagnostic probe (`evals/`)
- [ ] Literature synthesis / failure-mode documentation (`research/`)

## Work Unit ID & Verdict
* **Work Unit:** `EXP-___` (or new proposal)
* **Verdict:** `baseline` | `supported` | `mixed` | `falsified`
* **Hardware Used:** (e.g., Apple M4 Max 128 GB MPS, RTX 4090 24 GB CUDA, DGX Spark)

## Key Empirical Findings (Positive or Negative)
* Summarize what worked, what broke, and any Tier-0 collapse/anisotropy alerts observed.

## Verification Checklist
- [ ] `pytest -q` passes locally
- [ ] `python experiments/validate_and_aggregate.py --check` passes locally
- [ ] No weights (`.pt`, `.safetensors`) or raw token shards (`.bin`, `.parquet`) committed
- [ ] `DECISIONS.md` updated if this settles or reframes an open hypothesis
