"""Validate all distributed JSON result cards under results/ and regenerate LEADERBOARD.md.

Acts as the SETI@home verification gate in CI so external AI agents and humans can submit
reproducible results (including falsified/negative results!) without unverified hype.

Usage:
  python experiments/validate_and_aggregate.py           # validate & write LEADERBOARD.md
  python experiments/validate_and_aggregate.py --check   # CI mode: fail if invalid or LEADERBOARD.md stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
QUEUE_PATH = REPO_ROOT / "experiments" / "queue.json"
LEADERBOARD_PATH = REPO_ROOT / "LEADERBOARD.md"

REQUIRED_TOP_KEYS = {
    "schema_version",
    "exp_id",
    "run_name",
    "date_utc",
    "contributor",
    "modality",
    "hardware",
    "model_summary",
    "compute_accounting",
    "metrics",
    "tier0_health",
    "verdict",
    "command",
    "notes",
}

ALLOWED_MODALITIES = {"text", "audio", "image", "trimodal"}
ALLOWED_VERDICTS = {"baseline", "supported", "mixed", "falsified"}


def validate_result_card(path: Path) -> list[str]:
    """Return a list of schema/scientific-hygiene errors (empty == valid)."""
    errors: list[str] = []
    try:
        card = json.loads(path.read_text())
    except Exception as exc:
        return [f"{path.name}: invalid JSON ({exc})"]

    missing = REQUIRED_TOP_KEYS - set(card.keys())
    if missing:
        errors.append(f"{path.name}: missing required keys {sorted(missing)}")
        return errors

    if card["modality"] not in ALLOWED_MODALITIES:
        errors.append(f"{path.name}: invalid modality '{card['modality']}' (expected {sorted(ALLOWED_MODALITIES)})")
    if card["verdict"] not in ALLOWED_VERDICTS:
        errors.append(f"{path.name}: invalid verdict '{card['verdict']}' (expected {sorted(ALLOWED_VERDICTS)})")

    # Scientific hygiene: NEVER allow a JEPA result card without Tier-0 representation health!
    t0 = card.get("tier0_health", {})
    for req_t0 in ("backbone_rankme_ratio", "backbone_isoscore", "backbone_sigreg", "alerts"):
        if req_t0 not in t0:
            errors.append(f"{path.name}: tier0_health missing mandatory diagnostic '{req_t0}'")

    # Compute accounting must include params & wall_clock or tokens/flops
    comp = card.get("compute_accounting", {})
    if "tokens_seen" not in comp and "total_active_flops" not in comp:
        errors.append(f"{path.name}: compute_accounting must include 'tokens_seen' or 'total_active_flops'")

    ms = card.get("model_summary", {})
    if "params" not in ms:
        errors.append(f"{path.name}: model_summary missing 'params'")

    return errors


def _fmt_num(val: Any, fmt: str = ".3f", fallback: str = "—") -> str:
    if val is None:
        return fallback
    try:
        return format(float(val), fmt)
    except Exception:
        return str(val)


def _fmt_int_short(val: Any) -> str:
    if val is None:
        return "—"
    v = float(val)
    if v >= 1e12:
        return f"{v/1e12:.2f}T"
    if v >= 1e9:
        return f"{v/1e9:.2f}B"
    if v >= 1e6:
        return f"{v/1e6:.1f}M"
    if v >= 1e3:
        return f"{v/1e3:.1f}K"
    return str(int(v))


def build_leaderboard_markdown(cards: list[dict[str, Any]], queue_data: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Verified Experiment Leaderboard (`jepa-research`)",
        "",
        "> Auto-generated from `results/*.json` by `experiments/validate_and_aggregate.py`.",
        "> **Policy:** Every JEPA claim MUST include Tier-0 representation health (`RankMe%`, `IsoScore`, `SIGReg`, alerts) and active compute accounting. **Falsified / negative results are first-class entries.**",
        "",
        "## 1. Verified Runs",
        "",
        "| Exp ID | Run | Modality | Params | Tokens | Val NLL / PPL | Primary Metric | KV MB/1K | RankMe% | IsoScore | Alerts | Verdict | Hardware |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    sorted_cards = sorted(cards, key=lambda c: (c["exp_id"], c["run_name"]))
    for c in sorted_cards:
        ms = c["model_summary"]
        comp = c["compute_accounting"]
        m = c["metrics"]
        t0 = c["tier0_health"]

        nll = m.get("val_ntp_loss")
        ppl = m.get("val_ppl")
        nll_ppl = f"{nll:.3f} / {ppl:.2f}" if (nll is not None and ppl is not None) else (
            f"{nll:.3f}" if nll is not None else "—"
        )
        primary = str(m.get("headline", "—")).replace("|", "·")
        kv = _fmt_num(ms.get("kv_cache_mb_per_1k_bf16"), ".2f")
        rm_pct = f"{100.0 * float(t0['backbone_rankme_ratio']):.1f}%" if t0.get("backbone_rankme_ratio") is not None else "—"
        iso = _fmt_num(t0.get("backbone_isoscore"), ".4f")
        alerts_n = len(t0.get("alerts", []))
        hw = c["hardware"].get("accelerator", "unknown")

        lines.append(
            f"| `{c['exp_id']}` | `{c['run_name']}` | {c['modality']} | {_fmt_int_short(ms.get('params'))} | "
            f"{_fmt_int_short(comp.get('tokens_seen'))} | {nll_ppl} | {primary} | {kv} | {rm_pct} | {iso} | "
            f"{alerts_n} | **{c['verdict']}** | {hw} |"
        )

    lines.extend([
        "",
        "## 2. Open Distributed Work Queue (`experiments/queue.json`)",
        "",
        "Agents and human contributors: pick any `open` unit below, follow [CONTRIBUTING_AGENTS.md](CONTRIBUTING_AGENTS.md), and submit a PR with your `results/<exp_id>_<run>.json` card.",
        "",
        "| ID | Priority | Modality | Hardware Tier | Est. Time | Status | Title |",
        "| :--- | :---: | :---: | :--- | :---: | :---: | :--- |",
    ])
    for wu in queue_data.get("work_units", []):
        lines.append(
            f"| `{wu['id']}` | {wu['priority']} | {wu['modality']} | `{wu['hardware_tier']}` | "
            f"{wu['estimated_runtime']} | `{wu['status']}` | {wu['title']} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Validate results/*.json and regenerate LEADERBOARD.md.")
    p.add_argument("--check", action="store_true", help="Fail non-zero if any card is invalid or LEADERBOARD.md is stale.")
    args = p.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    card_paths = sorted(RESULTS_DIR.glob("*.json"))
    all_errors: list[str] = []
    cards: list[dict[str, Any]] = []
    for path in card_paths:
        errs = validate_result_card(path)
        if errs:
            all_errors.extend(errs)
        else:
            cards.append(json.loads(path.read_text()))

    if not QUEUE_PATH.exists():
        all_errors.append("Missing experiments/queue.json")
        queue_data: dict[str, Any] = {}
    else:
        queue_data = json.loads(QUEUE_PATH.read_text())

    if all_errors:
        for e in all_errors:
            print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    rendered = build_leaderboard_markdown(cards, queue_data)
    if args.check:
        if not LEADERBOARD_PATH.exists() or LEADERBOARD_PATH.read_text() != rendered:
            print("ERROR: LEADERBOARD.md is out of date. Run: python experiments/validate_and_aggregate.py", file=sys.stderr)
            sys.exit(1)
        print(f"OK: {len(cards)} result cards valid and LEADERBOARD.md up to date.")
    else:
        LEADERBOARD_PATH.write_text(rendered)
        print(f"Validated {len(cards)} result cards and updated {LEADERBOARD_PATH}.")


if __name__ == "__main__":
    main()
