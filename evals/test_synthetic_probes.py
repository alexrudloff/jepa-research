"""Tests validating the Step-1 Synthetic Truth Bench generators."""

from evals.synthetic_probes import (
    build_full_synthetic_bench,
    generate_centroid_blur_probes,
    generate_entity_tracking_probes,
    generate_exact_copy_probes,
    generate_flipflop_probes,
    generate_mqar_probes,
    generate_negation_contrast_probes,
    generate_prosqa_dag_probes,
)


def test_all_synthetic_generators_valid_and_deterministic():
    b1 = build_full_synthetic_bench(seed=0)
    b2 = build_full_synthetic_bench(seed=0)
    assert b1 == b2
    assert set(b1.keys()) == {
        "centroid_blur",
        "flipflop",
        "mqar",
        "entity_tracking",
        "prosqa_d4",
        "prosqa_d8_ood",
        "negation_contrast",
        "exact_copy",
    }

    cb = generate_centroid_blur_probes(n=20, k=8, seed=0)
    assert all(len(set(x.valid_completions)) == 8 for x in cb)

    ff = generate_flipflop_probes(n=20, seq_len=32, seed=1)
    assert all(0 <= x.gold_index < len(x.choices) for x in ff)

    mqar = generate_mqar_probes(n=20, num_pairs=12, seed=2)
    assert all(len(set(x.choices)) == 4 for x in mqar)

    et = generate_entity_tracking_probes(n=20, num_boxes=5, num_ops=6, seed=3)
    assert all(len(x.prefix_steps) == len(x.gold_states) for x in et)

    dag = generate_prosqa_dag_probes(n=20, depth=6, seed=4)
    assert all(x.metadata["depth"] == 6 and len(x.choices) == 2 for x in dag)

    neg = generate_negation_contrast_probes(n=20, seed=5)
    assert all(x.pos_gold_index != x.neg_gold_index for x in neg)

    cpy = generate_exact_copy_probes(n=20, token_len=8, seed=6)
    assert all(len(set(x.choices)) == 4 and x.choices[x.gold_index].strip() == x.metadata["serial"] for x in cpy)
