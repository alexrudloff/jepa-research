"""EXP-026 Pure-Python Benchmarks: Multi-Cartridge Composition, Cross-Cartridge 2-Hop Math & Diverse Self-Study.

Zero MLX/PyTorch dependency so all datasets, cross-cartridge arithmetic verifiers, and zero-leakage
disjointness checks are 100% unit-testable under standard `pytest`.
"""

from __future__ import annotations

from typing import Any

from jepa_lm.exp024_benchmarks import build_private_enterprise_dossier


# =============================================================================
# 1. Cartridge 3: Brand-New Disjoint Private Dossier (Helios Bio Compound Catalog)
# =============================================================================


def build_second_private_dossier() -> dict[str, Any]:
    """Build Cartridge 3 (`Helios Bio Compound Catalog`, 24 fictional compounds, 0% pretraining overlap)."""
    # (compound, director, site_city, trial_cost, unit_price, batch_size, code_tag, linked_project)
    compounds = [
        ("Vega", "Dr. Aaron Vance", "Basel", 24000, 120, 200, "HX-101", "Helios"),
        ("Luma", "Dr. Mei Chen", "Heidelberg", 36000, 150, 240, "HX-102", "Cobalt"),
        ("Nyx", "Dr. Omar Farouk", "Leiden", 18000, 90, 200, "HX-103", "Vesper"),
        ("Talis", "Dr. Ingrid Solberg", "Gothenburg", 42000, 140, 300, "HX-104", "Kestrel"),
        ("Sora", "Dr. Rafael Mendez", "Valencia", 30000, 100, 300, "HX-105", "Orchid"),
        ("Kairo", "Dr. Nadia Petrova", "Brno", 48000, 160, 300, "HX-106", "Solstice"),
        ("Riven", "Dr. Gareth Evans", "Cardiff", 27000, 90, 300, "HX-107", "Boreal"),
        ("Zara", "Dr. Leila Haddad", "Tunis", 54000, 180, 300, "HX-108", "Cinder"),
        ("Onyx", "Dr. Henrik Olsen", "Odense", 32000, 160, 200, "HX-109", "Zephyr"),
        ("Pyra", "Dr. Carmen Silva", "Porto", 25000, 125, 200, "HX-110", "Quartz"),
        ("Aurelia", "Dr. Tariq Al-Mansoor", "Muscat", 45000, 150, 300, "HX-111", "Mirage"),
        ("Vortex", "Dr. Anja Novak", "Graz", 21000, 70, 300, "HX-112", "Obsidian"),
        ("Sylph", "Dr. Benoit Laurent", "Grenoble", 60000, 200, 300, "HX-113", "Lantern"),
        ("Draco", "Dr. Eleni Georgiou", "Patras", 28000, 140, 200, "HX-114", "Trident"),
        ("Cygnus", "Dr. Samuel Brooks", "Tacoma", 50000, 250, 200, "HX-115", "Sequoia"),
        ("Thalia", "Dr. Astrid Lind", "Lund", 22000, 110, 200, "HX-116", "Halcyon"),
        ("Indra", "Dr. Vikram Rao", "Mysore", 39000, 130, 300, "HX-117", "Monolith"),
        ("Breeze", "Dr. Marc Gagnon", "Halifax", 34000, 170, 200, "HX-118", "Cascade"),
        ("Lumen", "Dr. Mikkel Holm", "Aalborg", 26000, 130, 200, "HX-119", "Polaris"),
        ("Florent", "Dr. Giulia Rossi", "Modena", 44000, 220, 200, "HX-120", "Veridian"),
        ("Galeon", "Dr. Owen Price", "Bath", 16000, 80, 200, "HX-121", "Tempest"),
        ("Nordic", "Dr. Karin Holm", "Umea", 35000, 175, 200, "HX-122", "Alabaster"),
        ("Andes", "Dr. Bruno Costa", "Recife", 29000, 145, 200, "HX-123", "Pinnacle"),
        ("Koral", "Dr. Min-Jae Park", "Daejeon", 52000, 260, 200, "HX-124", "Aether"),
    ]

    lines = [
        "# Helios Bio Clinical Compound & Pricing Catalog (Confidential 2026)",
        "Use this exact catalog to answer questions about Helios Bio compounds, directors, lab sites, trial costs, and unit prices.",
        "",
    ]
    for comp, director, city, cost, price, batch, tag, linked in compounds:
        lines.append(
            f"- Compound {comp} (catalog code {tag}): directed by {director} at {city} Lab, "
            f"Phase-3 trial cost ${cost}, unit price ${price}, batch size {batch} vials, partnered with Meridian Project {linked}."
        )
    dossier_text = "\n".join(lines) + "\n"

    # 24 held-out direct retrieval questions for Cartridge 3
    heldout_direct_qa: list[dict[str, str]] = []
    for i, (comp, director, city, cost, price, batch, tag, linked) in enumerate(compounds):
        if i % 3 == 0:
            heldout_direct_qa.append({
                "question": f"Which Helios Bio compound has catalog code {tag}? Reply with just the compound name.",
                "gold": comp,
            })
        elif i % 3 == 1:
            heldout_direct_qa.append({
                "question": f"Which lab city develops Helios Bio Compound {comp}? Reply with just the city name.",
                "gold": city,
            })
        else:
            heldout_direct_qa.append({
                "question": f"Who directs Helios Bio Compound {comp}? Reply with just the full name.",
                "gold": director,
            })

    return {
        "dossier_text": dossier_text,
        "records": compounds,
        "heldout_direct_qa": heldout_direct_qa,
    }


# =============================================================================
# 2. Cross-Cartridge 2-Hop Math Questions (Requires BOTH Cartridge 2 AND Cartridge 3!)
# =============================================================================


def build_cross_cartridge_multihop_qa() -> list[dict[str, str]]:
    """Build 24 deterministic 2-hop math questions requiring BOTH Meridian Labs (C2) AND Helios Bio (C3)!"""
    # Exact records matching exp024_benchmarks.build_private_enterprise_dossier()
    c2_records = [
        ("Helios", "Dr. Maya Lin", "Oslo", 2021, 48000, 8, "Aurora", "NordicGrid"),
        ("Cobalt", "Marcus Vance", "Zurich", 2022, 72000, 12, "Glacier", "AlpenLab"),
        ("Vesper", "Priya Nair", "Austin", 2020, 60000, 10, "Canyon", "RedMesa"),
        ("Kestrel", "Tomasz Nowak", "Gdansk", 2023, 36000, 6, "Baltic", "AmberWave"),
        ("Orchid", "Elena Rostova", "Vienna", 2019, 84000, 14, "Danube", "CrownBio"),
        ("Solstice", "Kenji Sato", "Sapporo", 2024, 54000, 9, "Snowfall", "HokkuTech"),
        ("Boreal", "Hannah Lindqvist", "Bergen", 2021, 96000, 16, "Fjord", "SeaVolt"),
        ("Cinder", "Mateo Alvarez", "Bilbao", 2022, 42000, 7, "Forge", "IberiaCore"),
        ("Zephyr", "Amara Okafor", "Nairobi", 2023, 66000, 11, "Savanna", "RiftSolar"),
        ("Quartz", "Liam Gallagher", "Galway", 2020, 30000, 5, "Clover", "WestBay"),
        ("Mirage", "Nadia Mansour", "Amman", 2021, 78000, 13, "Dune", "PetraSys"),
        ("Obsidian", "Viktor Horvath", "Szeged", 2024, 45000, 9, "Basalt", "TiszaAI"),
        ("Lantern", "Chloe Beaumont", "Lyon", 2019, 88000, 11, "Rhone", "LumiereLab"),
        ("Trident", "Nikos Papadopoulos", "Thessaloniki", 2022, 56000, 8, "Aegean", "ThraceNet"),
        ("Sequoia", "Devon Brooks", "Portland", 2023, 90000, 15, "Timber", "CascadeOps"),
        ("Halcyon", "Sofia Lindholm", "Uppsala", 2020, 40000, 8, "Meadow", "VasaMed"),
        ("Monolith", "Arjun Mehta", "Pune", 2021, 75000, 15, "Deccan", "Sahyadri"),
        ("Cascade", "Claire Tremblay", "Quebec", 2024, 64000, 8, "Maple", "LaurentLab"),
        ("Polaris", "Soren Jensen", "Aarhus", 2022, 52000, 13, "Beacon", "Jutland"),
        ("Veridian", "Isabella Conti", "Bologna", 2023, 81000, 9, "Cypress", "EmiliaChip"),
        ("Tempest", "Darius Cole", "Bristol", 2019, 32000, 4, "Gale", "SevernWave"),
        ("Alabaster", "Freya Bergstrom", "Malmo", 2020, 70000, 14, "Chalk", "Oresund"),
        ("Pinnacle", "Lucas Ferreira", "Curitiba", 2021, 48000, 12, "Summit", "Araucaria"),
        ("Aether", "Yuna Kim", "Busan", 2024, 96000, 12, "Harbor", "Haeundae"),
    ]
    c3 = build_second_private_dossier()["records"]

    qa_list: list[dict[str, str]] = []
    for i, (m_rec, h_rec) in enumerate(zip(c2_records, c3)):
        proj, lead, m_city, _yr, q_bud, head, code, partner = m_rec
        comp, director, h_city, cost, price, batch, tag, linked = h_rec
        assert linked == proj

        if i % 3 == 0:
            # Cross-cartridge sum: C2 quarterly budget (via project lead) + C3 Phase-3 trial cost (via catalog code)
            ans = q_bud + cost
            qa_list.append({
                "question": (
                    f"Add the quarterly budget of the Meridian Labs project led by {lead} "
                    f"to the Phase-3 trial cost of Helios Bio compound {tag}. "
                    f"Put the total dollar amount in \\boxed{{}}."
                ),
                "gold": str(ans),
                "requires": "C2+C3_sum",
            })
        elif i % 3 == 1:
            # Cross-cartridge difference: C2 quarterly budget (via codename) minus C3 trial cost (via compound name)
            ans = q_bud - cost
            qa_list.append({
                "question": (
                    f"How many dollars larger is the quarterly budget of the Meridian Labs project codenamed {code} "
                    f"than the Phase-3 trial cost of Helios Bio Compound {comp}? "
                    f"Put the final number in \\boxed{{}}."
                ),
                "gold": str(ans),
                "requires": "C2+C3_diff",
            })
        else:
            # Cross-cartridge multiplication: C2 team headcount (via partner lab) * C3 unit price (via director)
            ans = head * price
            qa_list.append({
                "question": (
                    f"Multiply the number of engineers on the Meridian Labs project partnered with {partner} "
                    f"by the unit price (in dollars) of the Helios Bio compound directed by {director}. "
                    f"Put the final number in \\boxed{{}}."
                ),
                "gold": str(ans),
                "requires": "C2+C3_mul",
            })
    return qa_list


# =============================================================================
# 3. Diverse Bidirectional Self-Study QA Curriculum for Compressed Trained Cartridges
# =============================================================================


def build_diverse_bidirectional_self_study_qa() -> list[dict[str, str]]:
    """Build 216 diverse bidirectional, multi-attribute, and summary QA pairs for Cartridge 2 (Meridian Labs),
    strictly disjoint from the exact held-out direct & 2-hop test questions in `exp024_benchmarks`!
    """
    records = [
        ("Helios", "Dr. Maya Lin", "Oslo", 2021, 48000, 8, "Aurora", "NordicGrid"),
        ("Cobalt", "Marcus Vance", "Zurich", 2022, 72000, 12, "Glacier", "AlpenLab"),
        ("Vesper", "Priya Nair", "Austin", 2020, 60000, 10, "Canyon", "RedMesa"),
        ("Kestrel", "Tomasz Nowak", "Gdansk", 2023, 36000, 6, "Baltic", "AmberWave"),
        ("Orchid", "Elena Rostova", "Vienna", 2019, 84000, 14, "Danube", "CrownBio"),
        ("Solstice", "Kenji Sato", "Sapporo", 2024, 54000, 9, "Snowfall", "HokkuTech"),
        ("Boreal", "Hannah Lindqvist", "Bergen", 2021, 96000, 16, "Fjord", "SeaVolt"),
        ("Cinder", "Mateo Alvarez", "Bilbao", 2022, 42000, 7, "Forge", "IberiaCore"),
        ("Zephyr", "Amara Okafor", "Nairobi", 2023, 66000, 11, "Savanna", "RiftSolar"),
        ("Quartz", "Liam Gallagher", "Galway", 2020, 30000, 5, "Clover", "WestBay"),
        ("Mirage", "Nadia Mansour", "Amman", 2021, 78000, 13, "Dune", "PetraSys"),
        ("Obsidian", "Viktor Horvath", "Szeged", 2024, 45000, 9, "Basalt", "TiszaAI"),
        ("Lantern", "Chloe Beaumont", "Lyon", 2019, 88000, 11, "Rhone", "LumiereLab"),
        ("Trident", "Nikos Papadopoulos", "Thessaloniki", 2022, 56000, 8, "Aegean", "ThraceNet"),
        ("Sequoia", "Devon Brooks", "Portland", 2023, 90000, 15, "Timber", "CascadeOps"),
        ("Halcyon", "Sofia Lindholm", "Uppsala", 2020, 40000, 8, "Meadow", "VasaMed"),
        ("Monolith", "Arjun Mehta", "Pune", 2021, 75000, 15, "Deccan", "Sahyadri"),
        ("Cascade", "Claire Tremblay", "Quebec", 2024, 64000, 8, "Maple", "LaurentLab"),
        ("Polaris", "Soren Jensen", "Aarhus", 2022, 52000, 13, "Beacon", "Jutland"),
        ("Veridian", "Isabella Conti", "Bologna", 2023, 81000, 9, "Cypress", "EmiliaChip"),
        ("Tempest", "Darius Cole", "Bristol", 2019, 32000, 4, "Gale", "SevernWave"),
        ("Alabaster", "Freya Bergstrom", "Malmo", 2020, 70000, 14, "Chalk", "Oresund"),
        ("Pinnacle", "Lucas Ferreira", "Curitiba", 2021, 48000, 12, "Summit", "Araucaria"),
        ("Aether", "Yuna Kim", "Busan", 2024, 96000, 12, "Harbor", "Haeundae"),
    ]
    # Collect exact held-out test questions to assert 0% exact overlap
    d = build_private_enterprise_dossier()
    forbidden = {x["question"] for x in d["heldout_direct_qa"] + d["heldout_multihop_qa"]}

    qa: list[dict[str, str]] = []
    for proj, lead, city, yr, q_bud, head, code, partner in records:
        pairs = [
            # Full record synthesis (critical for multi-hop recall!)
            (
                f"Summarize all Meridian Labs registry details for Project {proj}.",
                f"Project {proj} (codename {code}) is led by {lead} in {city}, launched in {yr}, "
                f"with a quarterly budget of ${q_bud}, {head} engineers, and partner lab {partner}.",
            ),
            # Lead -> full profile (different phrasing from held-out!)
            (
                f"What project does {lead} manage at Meridian Labs, and what are its budget and headcount?",
                f"{lead} manages Project {proj} in {city} with a quarterly budget of ${q_bud} and {head} engineers.",
            ),
            # Codename -> full profile
            (
                f"Give the project name, lead, and quarterly budget associated with codename {code}.",
                f"Codename {code} belongs to Project {proj}, led by {lead}, with a quarterly budget of ${q_bud}.",
            ),
            # City -> project & headcount
            (
                f"What Meridian Labs project operates in {city}, and how many engineers work on it?",
                f"Project {proj} (codename {code}) operates in {city} under {lead} with {head} engineers.",
            ),
            # Partner lab -> project & budget
            (
                f"Describe the Meridian Labs project collaborating with {partner}.",
                f"Partner lab {partner} works with Project {proj} in {city}, which has {head} engineers and a ${q_bud} quarterly budget.",
            ),
            # Launch year + codename lookup
            (
                f"When was Project {proj} launched and what is its codename?",
                f"Project {proj} was launched in {yr} under codename {code}.",
            ),
            # Budget & headcount focused
            (
                f"How large is the budget and engineering team for Project {proj}?",
                f"Project {proj} has a quarterly budget of ${q_bud} and a team of {head} engineers.",
            ),
            # Direct short factual recall (forward)
            (
                f"Name the city and partner lab for Project {proj}.",
                f"{city} and {partner}.",
            ),
            # Direct short factual recall (reverse from lead)
            (
                f"Which city and partner lab are tied to {lead}'s Meridian Labs project?",
                f"{city} and {partner} (Project {proj}).",
            ),
        ]
        for q, a in pairs:
            assert q not in forbidden, f"Leakage into held-out question: {q}"
            qa.append({"question": q, "answer": a})
    return qa
