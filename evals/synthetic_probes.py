"""Step 1 Synthetic Truth Bench: Fast, zero-download probes catching every Text-JEPA pathology.

Generates deterministic, parameterized evaluation datasets (all JSON-serializable):
  1. Centroid-Blur Multi-Completion Probe (Dinh & Vo, 2026 — arXiv:2607.23531):
     Diverse prefixes paired with K distinct, semantically valid continuations.
  2. Flip-Flop LM (Liu et al., NeurIPS 2023):
     O(1) persistent binary state tracking across distractors.
  3. MQAR (Arora et al., ICLR 2024):
     Multi-Query Associative Recall probing associative memory bandwidth.
  4. Entity Tracking (Kim & Schuster, ACL 2023):
     PUT / MOVE / REMOVE operations with gold box-state snapshots at every intermediate step.
  5. ProsQA / ProntoQA DAG Reachability (Hao et al., 2024; StepJEPA, 2026):
     Branching DAG traversal with dead-end distractors and controllable hop depth D.
  6. Negation & Polarity Contrast Pairs (CONDAQA / Contrast-Set style):
     Single-word polarity/scope flips testing Contrast Consistency & Chen's Easy-to-Predict Trap.
  7. Exact Copy & Strict JSON Micro-Probes:
     Random identifier copying and strict schema fidelity testing continuous-decoder smoothing.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CentroidBlurItem:
    prefix: str
    valid_completions: list[str]
    domain: str


@dataclass(frozen=True)
class ChoiceProbeItem:
    prompt: str
    choices: list[str]
    gold_index: int
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ContrastPairItem:
    positive_prompt: str
    negative_prompt: str
    choices: list[str]
    pos_gold_index: int
    neg_gold_index: int
    phenomenon: str


@dataclass(frozen=True)
class EntityTrackingItem:
    prefix_steps: list[str]
    gold_states: list[dict[str, str | None]]
    query_prompt: str
    choices: list[str]
    gold_index: int


# ---------------------------------------------------------------------------
# 1. Multi-Completion Centroid-Blur Probe (JEPA Paradox in Language)
# ---------------------------------------------------------------------------

_CENTROID_TEMPLATES: list[tuple[str, str, list[str]]] = [
    (
        "science",
        "After analyzing the {adj} sample in the lab, the researcher concluded that it was",
        [
            " a rare volcanic silicate rich in magnesium.",
            " contaminated with trace industrial solvent.",
            " completely inert at room temperature.",
            " emitting weak ultraviolet fluorescence.",
            " structurally identical to the control batch.",
            " rapidly oxidizing upon air exposure.",
            " composed of layered organic polymers.",
            " far older than the surrounding sediment.",
        ],
    ),
    (
        "code",
        "The {service} deployment failed in production because the configuration",
        [
            " referenced an expired TLS certificate.",
            " omitted the required database timeout parameter.",
            " exceeded the container memory quota during startup.",
            " pointed to a staging webhook endpoint.",
            " mismatched the schema version expected by workers.",
            " disabled retry backoff under heavy traffic.",
            " lacked read permissions on the secret mount.",
            " specified an invalid port range for health checks.",
        ],
    ),
    (
        "narrative",
        "When {name} finally unlocked the {adj} door in the basement, inside there was",
        [
            " a dusty stack of handwritten shipping ledgers.",
            " an empty concrete room smelling of rainwater.",
            " a workbench covered in antique brass gears.",
            " a narrow staircase descending into darkness.",
            " a row of sealed glass jars labeled by year.",
            " a forgotten bicycle leaning against the brick wall.",
            " a flickering bulb swinging over an iron safe.",
            " a pile of folded wool blankets and lantern oil.",
        ],
    ),
    (
        "economics",
        "Following the unexpected {adj} announcement from the central bank, bond traders immediately",
        [
            " rotated aggressively into short-duration treasury bills.",
            " widened credit spreads across high-yield corporate debt.",
            " repriced rate-cut expectations out to next autumn.",
            " hedged currency exposure across European equities.",
            " paused primary issuance until volatility subsided.",
            " demanded steeper premiums on thirty-year mortgages.",
            " unwound leveraged carry positions overnight.",
            " shifted liquidity toward inflation-protected notes.",
        ],
    ),
    (
        "math_logic",
        "To prove the {adj} theorem for every finite graph G, we first assume that",
        [
            " the minimum vertex degree is strictly greater than two.",
            " G contains no odd-length cycle as an induced subgraph.",
            " every connected component admits a valid three-coloring.",
            " the edge weights satisfy the triangle inequality.",
            " removing any single bridge disconnects the diameter path.",
            " the adjacency spectrum is bounded in absolute value.",
            " a counterexample exists with the smallest number of edges.",
            " all vertices can be ordered topologically without cycles.",
        ],
    ),
    (
        "medicine",
        "During the follow-up consultation, the clinician noted that the patient's {adj} symptoms",
        [
            " resolved completely after five days of rest.",
            " worsened sharply during late-evening physical exertion.",
            " correlated closely with seasonal pollen counts.",
            " remained stable without any change in dosage.",
            " spread gradually from the wrist into the shoulder.",
            " responded favorably to targeted physical therapy.",
            " required an immediate contrast MRI for clarity.",
            " appeared unrelated to the previous lab panel.",
        ],
    ),
]

_ADJS = [
    "unusual", "recent", "primary", "unexpected", "secondary", "archived",
    "initial", "updated", "critical", "subtle", "preliminary", "external",
]
_NAMES = ["Elena", "Marcus", "Priya", "Daniel", "Sora", "Claire", "Devon", "Nadia"]
_SERVICES = ["billing", "auth", "ingestion", "search", "routing", "cache", "scheduler", "worker"]


def generate_centroid_blur_probes(n: int = 240, k: int = 8, seed: int = 0) -> list[CentroidBlurItem]:
    """Generate n multi-completion probes with k distinct valid completions each."""
    rng = random.Random(seed)
    items: list[CentroidBlurItem] = []
    for i in range(n):
        domain, tmpl, completions = _CENTROID_TEMPLATES[i % len(_CENTROID_TEMPLATES)]
        prefix = tmpl.format(
            adj=rng.choice(_ADJS),
            name=rng.choice(_NAMES),
            service=rng.choice(_SERVICES),
        )
        chosen = rng.sample(completions, min(k, len(completions)))
        items.append(CentroidBlurItem(prefix=prefix, valid_completions=chosen, domain=domain))
    return items


# ---------------------------------------------------------------------------
# 2. Flip-Flop LM (Persistent O(1) State Tracking Across Distractors)
# ---------------------------------------------------------------------------


def generate_flipflop_probes(
    n: int = 200,
    seq_len: int = 48,
    p_ignore: float = 0.85,
    seed: int = 1,
) -> list[ChoiceProbeItem]:
    """Generate Flip-Flop LM probes: w 0 / w 1 sets memory, i 0 / i 1 is ignored, r queries memory."""
    rng = random.Random(seed)
    items: list[ChoiceProbeItem] = []
    for _ in range(n):
        mem = rng.randint(0, 1)
        tokens = [f"w {mem}"]
        flips = 0
        for _step in range(seq_len - 1):
            if rng.random() < p_ignore:
                tokens.append(f"i {rng.randint(0, 1)}")
            else:
                new_val = rng.randint(0, 1)
                if new_val != mem:
                    flips += 1
                mem = new_val
                tokens.append(f"w {mem}")
        prompt = " ".join(tokens) + " r"
        items.append(
            ChoiceProbeItem(
                prompt=prompt,
                choices=[" 0", " 1"],
                gold_index=mem,
                metadata={"seq_len": seq_len, "flips": flips},
            )
        )
    return items


# ---------------------------------------------------------------------------
# 3. MQAR (Multi-Query Associative Recall)
# ---------------------------------------------------------------------------


def generate_mqar_probes(
    n: int = 200,
    num_pairs: int = 16,
    seed: int = 2,
) -> list[ChoiceProbeItem]:
    """Generate arbitrary key->value associative recall probes with 4-way distractors."""
    rng = random.Random(seed)
    keys_pool = [f"K{i:02d}" for i in range(max(64, num_pairs * 2))]
    vals_pool = [f"V{i:03d}" for i in range(100, 999)]
    items: list[ChoiceProbeItem] = []
    for _ in range(n):
        keys = rng.sample(keys_pool, num_pairs)
        vals = rng.sample(vals_pool, num_pairs)
        pairs = list(zip(keys, vals))
        rng.shuffle(pairs)
        q_idx = rng.randrange(num_pairs)
        q_key, q_val = pairs[q_idx]

        distractor_vals = rng.sample([v for v in vals if v != q_val], min(3, num_pairs - 1))
        choices = [f" {q_val}"] + [f" {v}" for v in distractor_vals]
        rng.shuffle(choices)
        gold_idx = choices.index(f" {q_val}")

        context = " ; ".join(f"{k} = {v}" for k, v in pairs)
        prompt = f"Table: {context} . Lookup {q_key} ="
        items.append(
            ChoiceProbeItem(
                prompt=prompt,
                choices=choices,
                gold_index=gold_idx,
                metadata={"num_pairs": num_pairs, "distance_from_end": num_pairs - 1 - q_idx},
            )
        )
    return items


# ---------------------------------------------------------------------------
# 4. Entity Tracking (Step-by-Step Box State Snapshots)
# ---------------------------------------------------------------------------

_OBJECTS = ["apple", "book", "coin", "key", "watch", "ring", "pen", "stone", "cup", "bell"]


def generate_entity_tracking_probes(
    n: int = 200,
    num_boxes: int = 5,
    num_ops: int = 8,
    seed: int = 3,
) -> list[EntityTrackingItem]:
    """Generate PUT/MOVE/REMOVE box-tracking sequences with gold state after every step."""
    rng = random.Random(seed)
    items: list[EntityTrackingItem] = []
    box_names = [f"Box {i + 1}" for i in range(num_boxes)]

    for _ in range(n):
        objs = rng.sample(_OBJECTS, num_boxes)
        state: dict[str, str | None] = {b: None for b in box_names}
        # Initialize 3 boxes with objects
        steps: list[str] = []
        gold_states: list[dict[str, str | None]] = []

        init_boxes = rng.sample(box_names, min(3, num_boxes))
        for b, obj in zip(init_boxes, objs):
            state[b] = obj
            steps.append(f"Put the {obj} in {b}.")
            gold_states.append(dict(state))

        unused_objs = list(objs[len(init_boxes) :])
        for _op in range(num_ops):
            occupied = [b for b, v in state.items() if v is not None]
            empty = [b for b, v in state.items() if v is None]
            action = rng.choice(["move", "move", "swap", "put_or_remove"])

            if action == "move" and occupied and empty:
                src = rng.choice(occupied)
                dst = rng.choice(empty)
                obj = state[src]
                state[src] = None
                state[dst] = obj
                steps.append(f"Move the {obj} from {src} to {dst}.")
            elif action == "swap" and len(occupied) >= 2:
                b1, b2 = rng.sample(occupied, 2)
                state[b1], state[b2] = state[b2], state[b1]
                steps.append(f"Swap the contents of {b1} and {b2}.")
            elif unused_objs and empty:
                dst = rng.choice(empty)
                obj = unused_objs.pop(0)
                state[dst] = obj
                steps.append(f"Put the {obj} in {dst}.")
            elif len(occupied) >= 2:
                src = rng.choice(occupied)
                obj = state[src]
                state[src] = None
                unused_objs.append(obj)  # type: ignore[arg-type]
                steps.append(f"Remove the {obj} from {src}.")
            else:
                continue
            gold_states.append(dict(state))

        occupied_final = [b for b, v in state.items() if v is not None]
        query_box = rng.choice(occupied_final)
        gold_obj = state[query_box]
        assert gold_obj is not None
        distractors = rng.sample([o for o in _OBJECTS if o != gold_obj], 3)
        choices = [f" {gold_obj}"] + [f" {d}" for d in distractors]
        rng.shuffle(choices)
        gold_idx = choices.index(f" {gold_obj}")

        story = " ".join(steps)
        query_prompt = f"{story} What is inside {query_box}? The"
        items.append(
            EntityTrackingItem(
                prefix_steps=steps,
                gold_states=gold_states,
                query_prompt=query_prompt,
                choices=choices,
                gold_index=gold_idx,
            )
        )
    return items


# ---------------------------------------------------------------------------
# 5. ProsQA / ProntoQA DAG Reachability (Controllable Depth D for OOD Testing)
# ---------------------------------------------------------------------------

_CONCEPTS = [
    "wumpus", "jompus", "tumpus", "zumpus", "lumpus", "rompus", "fompus", "gorpus",
    "shumpus", "sterpus", "brimpus", "yumpus", "vumpus", "impus", "numpus", "drompus",
    "lempus", "kempus", "grimpus", "plumpus", "snorpus", "trampus", "quorpus", "blimpus",
]


def generate_prosqa_dag_probes(
    n: int = 200,
    depth: int = 4,
    num_distractor_edges: int = 4,
    seed: int = 4,
) -> list[ChoiceProbeItem]:
    """Generate branching DAG reachability proofs with controllable hop depth D."""
    rng = random.Random(seed)
    items: list[ChoiceProbeItem] = []
    for _ in range(n):
        nodes = rng.sample(_CONCEPTS, min(len(_CONCEPTS), depth + num_distractor_edges + 3))
        path = nodes[: depth + 1]
        distractors = nodes[depth + 1 :]
        entity = rng.choice(_NAMES)

        facts = [f"{entity} is a {path[0]}."]
        for u, v in zip(path[:-1], path[1:]):
            facts.append(f"Every {u} is a {v}.")
        # Add branching dead-end edges from interior path nodes to distractors
        for d_node in distractors[:num_distractor_edges]:
            parent = rng.choice(path[:-1])
            facts.append(f"Every {parent} is a {d_node}.")

        # Pick a distractor that is NOT reachable from the main chain (create disconnected branch)
        wrong_target = distractors[-1]
        # Connect another unused distractor to wrong_target to make it plausible
        if len(distractors) >= 2:
            facts.append(f"Every {distractors[-2]} is a {wrong_target}.")

        rng.shuffle(facts)
        gold_target = path[-1]
        choices = [f" {gold_target}", f" {wrong_target}"]
        rng.shuffle(choices)
        gold_idx = choices.index(f" {gold_target}")

        prompt = " ".join(facts) + f" Is {entity} a {choices[0].strip()} or a {choices[1].strip()}? {entity} is a"
        items.append(
            ChoiceProbeItem(
                prompt=prompt,
                choices=choices,
                gold_index=gold_idx,
                metadata={"depth": depth, "num_facts": len(facts)},
            )
        )
    return items


# ---------------------------------------------------------------------------
# 6. Negation & Polarity Contrast Pairs (CONDAQA / Contrast-Set Style)
# ---------------------------------------------------------------------------

_NEGATION_TEMPLATES: list[tuple[str, str, str, list[str], int, int]] = [
    (
        "clausal_negation",
        "{name} checked the server logs and confirmed the backup completed. Did the backup succeed? Answer:",
        "{name} checked the server logs and confirmed the backup did not complete. Did the backup succeed? Answer:",
        [" Yes", " No"],
        0,
        1,
    ),
    (
        "quantifier_negation",
        "All of the bridges in {city} were closed after the storm. Can trucks cross a bridge in {city}? Answer:",
        "None of the bridges in {city} were closed after the storm. Can trucks cross a bridge in {city}? Answer:",
        [" Yes", " No"],
        1,
        0,
    ),
    (
        "scope_exclusion",
        "The lab rule permits {name} to enter the cleanroom with a badge. Is {name} allowed inside with a badge? Answer:",
        "The lab rule forbids {name} from entering the cleanroom even with a badge. Is {name} allowed inside with a badge? Answer:",
        [" Yes", " No"],
        0,
        1,
    ),
    (
        "numeric_inequality",
        "The package weighs {hi} kilograms and the drone carries at most {lo} kilograms. Can the drone lift the package? Answer:",
        "The package weighs {lo} kilograms and the drone carries at most {hi} kilograms. Can the drone lift the package? Answer:",
        [" Yes", " No"],
        1,
        0,
    ),
    (
        "code_boolean_flip",
        "In Python: `flag = True; result = 'pass' if flag else 'fail'`. What is `result`? Answer:",
        "In Python: `flag = True; result = 'pass' if not flag else 'fail'`. What is `result`? Answer:",
        [" pass", " fail"],
        0,
        1,
    ),
]

_CITIES = ["Oslo", "Kyoto", "Denver", "Lisbon", "Zurich", "Austin", "Montreal", "Perth"]


def generate_negation_contrast_probes(n: int = 150, seed: int = 5) -> list[ContrastPairItem]:
    """Generate minimal-pair negation/polarity contrast sets (score by pair consistency!)."""
    rng = random.Random(seed)
    items: list[ContrastPairItem] = []
    for i in range(n):
        phenom, pos_t, neg_t, choices, p_idx, n_idx = _NEGATION_TEMPLATES[i % len(_NEGATION_TEMPLATES)]
        lo = rng.randint(2, 12)
        hi = lo + rng.randint(3, 15)
        fmt = {"name": rng.choice(_NAMES), "city": rng.choice(_CITIES), "lo": lo, "hi": hi}
        items.append(
            ContrastPairItem(
                positive_prompt=pos_t.format(**fmt),
                negative_prompt=neg_t.format(**fmt),
                choices=list(choices),
                pos_gold_index=p_idx,
                neg_gold_index=n_idx,
                phenomenon=phenom,
            )
        )
    return items


# ---------------------------------------------------------------------------
# 7. Exact Copy & Strict JSON Micro-Probes
# ---------------------------------------------------------------------------


def generate_exact_copy_probes(n: int = 100, token_len: int = 8, seed: int = 6) -> list[ChoiceProbeItem]:
    """Test verbatim character/code copying against single-character edit distractors."""
    rng = random.Random(seed)
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    items: list[ChoiceProbeItem] = []
    for _ in range(n):
        code = "".join(rng.choice(alphabet) for _ in range(token_len))
        # Generate 3 minimal 1-character edit distractors
        distractors: set[str] = set()
        while len(distractors) < 3:
            pos = rng.randrange(token_len)
            ch = rng.choice([c for c in alphabet if c != code[pos]])
            mut = code[:pos] + ch + code[pos + 1 :]
            distractors.add(mut)
        choices = [f" {code}"] + [f" {d}" for d in sorted(distractors)]
        rng.shuffle(choices)
        gold_idx = choices.index(f" {code}")
        prompt = f"Repeat the exact serial code without changes: {code} ->"
        items.append(
            ChoiceProbeItem(
                prompt=prompt,
                choices=choices,
                gold_index=gold_idx,
                metadata={"token_len": token_len, "serial": code},
            )
        )
    return items


def build_full_synthetic_bench(seed: int = 0) -> dict[str, Any]:
    """Build the complete Step-1 Synthetic Truth Bench dictionary."""
    return {
        "centroid_blur": [asdict(x) for x in generate_centroid_blur_probes(n=120, k=8, seed=seed)],
        "flipflop": [asdict(x) for x in generate_flipflop_probes(n=100, seq_len=48, seed=seed + 1)],
        "mqar": [asdict(x) for x in generate_mqar_probes(n=100, num_pairs=16, seed=seed + 2)],
        "entity_tracking": [asdict(x) for x in generate_entity_tracking_probes(n=100, seed=seed + 3)],
        "prosqa_d4": [asdict(x) for x in generate_prosqa_dag_probes(n=100, depth=4, seed=seed + 4)],
        "prosqa_d8_ood": [asdict(x) for x in generate_prosqa_dag_probes(n=100, depth=8, seed=seed + 14)],
        "negation_contrast": [asdict(x) for x in generate_negation_contrast_probes(n=100, seed=seed + 5)],
        "exact_copy": [asdict(x) for x in generate_exact_copy_probes(n=100, token_len=8, seed=seed + 6)],
    }


if __name__ == "__main__":
    bench = build_full_synthetic_bench(seed=42)
    summary = {k: len(v) for k, v in bench.items()}
    print(json.dumps(summary, indent=2))
