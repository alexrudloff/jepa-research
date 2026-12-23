"""EXP-024 Pure-Python Benchmarks, REAP / Contrastive-REAP Saliency Math, and Synthetic Private Dossier.

Zero MLX/PyTorch dependency so all datasets, saliency math, expert overlap metrics, and 2-hop
Cartridge reasoning verifiers are 100% deterministic and unit-testable under standard `pytest`.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np


def _normalize_math_answer(ans: str) -> str:
    s = ans.strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace(",", "").strip().rstrip(".")
    try:
        v = float(s)
        if math.isfinite(v) and abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        if math.isfinite(v):
            return f"{v:.6g}"
    except Exception:
        pass
    return s.replace(" ", "")


def extract_final_answer(text: str) -> str:
    """Extract canonical final answer from `\\boxed{...}`, `#### ...`, or last numeric token."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + len("\\boxed{")
        for pos in range(start, len(text)):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                if depth == 0:
                    return _normalize_math_answer(text[start:pos])
                depth -= 1
    m = re.findall(r"####\s*([^\n]+)", text)
    if m:
        return _normalize_math_answer(m[-1])
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if nums:
        return _normalize_math_answer(nums[-1])
    return ""


def answers_match(pred: str, gold: str) -> bool:
    p = _normalize_math_answer(pred)
    g = _normalize_math_answer(gold)
    if not p or not g:
        return False
    if p == g:
        return True

    def _to_float(x: str) -> float | None:
        m = re.fullmatch(r"\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", x)
        if m:
            den = float(m.group(2))
            return float(m.group(1)) / den if abs(den) > 1e-12 else None
        if "/" in x and len(x.split("/")) == 2:
            try:
                num, den = float(x.split("/")[0]), float(x.split("/")[1])
                return num / den if abs(den) > 1e-12 else None
            except Exception:
                return None
        try:
            return float(x)
        except Exception:
            return None

    pf, gf = _to_float(p), _to_float(g)
    if pf is not None and gf is not None:
        return abs(pf - gf) <= 1e-4 * max(1.0, abs(gf))
    return False


def build_core_factual_knowledge_suite() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Deterministic 120-item single-hop factual recall dataset split 60 cal / 60 disjoint held-out test."""
    capitals = [
        ("France", "Paris"), ("Japan", "Tokyo"), ("Germany", "Berlin"), ("Italy", "Rome"),
        ("Spain", "Madrid"), ("Canada", "Ottawa"), ("Brazil", "Brasilia"), ("Australia", "Canberra"),
        ("Egypt", "Cairo"), ("Greece", "Athens"), ("Sweden", "Stockholm"), ("Norway", "Oslo"),
        ("Poland", "Warsaw"), ("Portugal", "Lisbon"), ("Austria", "Vienna"), ("Belgium", "Brussels"),
        ("Switzerland", "Bern"), ("Netherlands", "Amsterdam"), ("Ireland", "Dublin"), ("Finland", "Helsinki"),
        ("Denmark", "Copenhagen"), ("Hungary", "Budapest"), ("Czech Republic", "Prague"), ("Turkey", "Ankara"),
        ("India", "New Delhi"), ("China", "Beijing"), ("South Korea", "Seoul"), ("Thailand", "Bangkok"),
        ("Vietnam", "Hanoi"), ("Mexico", "Mexico City"), ("Argentina", "Buenos Aires"), ("Chile", "Santiago"),
        ("Peru", "Lima"), ("Colombia", "Bogota"), ("Kenya", "Nairobi"), ("Morocco", "Rabat"),
        ("Russia", "Moscow"), ("Ukraine", "Kyiv"), ("Romania", "Bucharest"), ("Bulgaria", "Sofia"),
        ("Croatia", "Zagreb"), ("Serbia", "Belgrade"), ("Iceland", "Reykjavik"), ("New Zealand", "Wellington"),
        ("Indonesia", "Jakarta"), ("Malaysia", "Kuala Lumpur"), ("Philippines", "Manila"), ("Pakistan", "Islamabad"),
        ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Saudi Arabia", "Riyadh"), ("Israel", "Jerusalem"),
        ("South Africa", "Pretoria"), ("Nigeria", "Abuja"), ("Ethiopia", "Addis Ababa"), ("Cuba", "Havana"),
        ("Jamaica", "Kingston"), ("Panama", "Panama City"), ("Uruguay", "Montevideo"), ("Ecuador", "Quito"),
    ]
    elements = [
        ("Gold", "Au"), ("Silver", "Ag"), ("Iron", "Fe"), ("Copper", "Cu"),
        ("Sodium", "Na"), ("Potassium", "K"), ("Mercury", "Hg"), ("Lead", "Pb"),
        ("Tin", "Sn"), ("Tungsten", "W"), ("Carbon", "C"), ("Oxygen", "O"),
        ("Hydrogen", "H"), ("Nitrogen", "N"), ("Helium", "He"), ("Neon", "Ne"),
        ("Chlorine", "Cl"), ("Calcium", "Ca"), ("Magnesium", "Mg"), ("Aluminum", "Al"),
        ("Silicon", "Si"), ("Phosphorus", "P"), ("Sulfur", "S"), ("Zinc", "Zn"),
        ("Nickel", "Ni"), ("Platinum", "Pt"), ("Uranium", "U"), ("Lithium", "Li"),
        ("Argon", "Ar"), ("Titanium", "Ti"),
    ]
    authors = [
        ("Hamlet", "Shakespeare"), ("Pride and Prejudice", "Austen"), ("1984", "Orwell"),
        ("The Great Gatsby", "Fitzgerald"), ("Moby-Dick", "Melville"), ("War and Peace", "Tolstoy"),
        ("Crime and Punishment", "Dostoevsky"), ("The Odyssey", "Homer"), ("Don Quixote", "Cervantes"),
        ("Frankenstein", "Shelley"), ("Dracula", "Stoker"), ("The Catcher in the Rye", "Salinger"),
        ("To Kill a Mockingbird", "Lee"), ("Brave New World", "Huxley"), ("Fahrenheit 451", "Bradbury"),
        ("The Hobbit", "Tolkien"), ("Dune", "Herbert"), ("Foundation", "Asimov"),
        ("Slaughterhouse-Five", "Vonnegut"), ("The Old Man and the Sea", "Hemingway"),
        ("Great Expectations", "Dickens"), ("Jane Eyre", "Bronte"), ("Wuthering Heights", "Bronte"),
        ("Les Miserables", "Hugo"), ("The Count of Monte Cristo", "Dumas"), ("The Trial", "Kafka"),
        ("One Hundred Years of Solitude", "Marquez"), ("The Iliad", "Homer"), ("Macbeth", "Shakespeare"),
        ("Animal Farm", "Orwell"),
    ]
    all_items: list[dict[str, str]] = []
    for country, cap in capitals:
        all_items.append({"rel": "capital", "entity": country, "prompt": f"The capital of {country} is", "answer": " " + cap})
    for elem, sym in elements:
        all_items.append({"rel": "element", "entity": elem, "prompt": f"The chemical symbol for {elem} is", "answer": " " + sym})
    for book, auth in authors:
        all_items.append({"rel": "author", "entity": book, "prompt": f"The author of {book} is", "answer": " " + auth})
    return [it for i, it in enumerate(all_items) if i % 2 == 0], [it for i, it in enumerate(all_items) if i % 2 == 1]


def load_math_benchmarks_from_json(cache_dir: str | Path, gsm_train_limit: int, gsm_test_limit: int, math_limit: int):
    d = Path(cache_dir)
    gsm_tr = json.loads((d / "gsm8k_train.json").read_text())[:gsm_train_limit]
    gsm_te = json.loads((d / "gsm8k_test.json").read_text())[:gsm_test_limit]
    math_te = json.loads((d / "math500_test.json").read_text())[:math_limit]
    return gsm_tr, gsm_te, math_te


# =============================================================================
# 1. Extended 180-Item World Knowledge Suite (60 Cal + 60 Core Test + 60 Long-Tail Test)
# =============================================================================


def build_extended_world_knowledge_suite() -> tuple[
    list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[str]
]:
    """Return `(cal_trivia_60, test_core_60, test_longtail_60, cal_encyclopedia_40)`.

    - `cal_trivia_60` & `test_core_60`: exact disjoint 60/60 capitals/elements/authors from EXP-023.
    - `test_longtail_60`: 60 harder/sparser factual trivia items (currencies, smaller capitals,
      Nobel laureates, historical years, rivers/mountains, inventors) that live in sparser MoE experts.
    - `cal_encyclopedia_40`: 40 zero-overlap factual prose calibration sentences (zero math!).
    """
    cal_core_60, test_core_60 = build_core_factual_knowledge_suite()

    longtail_pairs: list[tuple[str, str, str]] = [
        # (rel, prompt, answer)
        ("currency", "The official currency of Japan is the", " Yen"),
        ("currency", "The official currency of Switzerland is the Swiss", " Franc"),
        ("currency", "The official currency of South Korea is the", " Won"),
        ("currency", "The official currency of Thailand is the", " Baht"),
        ("currency", "The official currency of Poland is the", " Zloty"),
        ("currency", "The official currency of Turkey is the", " Lira"),
        ("currency", "The official currency of South Africa is the", " Rand"),
        ("currency", "The official currency of Vietnam is the", " Dong"),
        ("currency", "The official currency of Brazil is the", " Real"),
        ("currency", "The official currency of Hungary is the", " Forint"),
        ("currency", "The official currency of Romania is the", " Leu"),
        ("currency", "The official currency of Israel is the", " Shekel"),
        ("currency", "The official currency of Malaysia is the", " Ringgit"),
        ("currency", "The official currency of Indonesia is the", " Rupiah"),
        ("currency", "The official currency of Saudi Arabia is the", " Riyal"),
        ("small_capital", "The capital of Kazakhstan is", " Astana"),
        ("small_capital", "The capital of Uzbekistan is", " Tashkent"),
        ("small_capital", "The capital of Mongolia is", " Ulaanbaatar"),
        ("small_capital", "The capital of Georgia is", " Tbilisi"),
        ("small_capital", "The capital of Armenia is", " Yerevan"),
        ("small_capital", "The capital of Azerbaijan is", " Baku"),
        ("small_capital", "The capital of Slovenia is", " Ljubljana"),
        ("small_capital", "The capital of Slovakia is", " Bratislava"),
        ("small_capital", "The capital of Estonia is", " Tallinn"),
        ("small_capital", "The capital of Latvia is", " Riga"),
        ("small_capital", "The capital of Lithuania is", " Vilnius"),
        ("small_capital", "The capital of Bolivia is", " Sucre"),
        ("small_capital", "The capital of Paraguay is", " Asuncion"),
        ("small_capital", "The capital of Madagascar is", " Antananarivo"),
        ("small_capital", "The capital of Bhutan is", " Thimphu"),
        ("geography", "The longest river in South America is the", " Amazon"),
        ("geography", "The longest river in Africa is the", " Nile"),
        ("geography", "The tallest mountain in Africa is Mount", " Kilimanjaro"),
        ("geography", "The largest desert in Asia is the", " Gobi"),
        ("geography", "The deepest oceanic trench on Earth is the", " Mariana"),
        ("geography", "The strait separating Spain and Morocco is the Strait of", " Gibraltar"),
        ("geography", "The largest lake in Africa by area is Lake", " Victoria"),
        ("geography", "The mountain range separating Europe and Asia is the", " Ural"),
        ("geography", "The ancient city of Petra is located in", " Jordan"),
        ("geography", "Machu Picchu is located in", " Peru"),
        ("science_history", "Penicillin was discovered in 1928 by Alexander", " Fleming"),
        ("science_history", "The polio vaccine was developed by Jonas", " Salk"),
        ("science_history", "The laws of planetary motion were formulated by Johannes", " Kepler"),
        ("science_history", "The periodic table of elements was organized by Dmitri", " Mendeleev"),
        ("science_history", "The first person to win two Nobel Prizes was Marie", " Curie"),
        ("science_history", "The structure of DNA was co-discovered by James Watson and Francis", " Crick"),
        ("science_history", "The theory of continental drift was proposed by Alfred", " Wegener"),
        ("science_history", "The planet with the most moons in the Solar System is", " Saturn"),
        ("science_history", "The closest star system to Earth after the Sun is Alpha", " Centauri"),
        ("science_history", "The hardest naturally occurring mineral is", " Diamond"),
        ("arts_history", "The painting The Starry Night was created by Vincent van", " Gogh"),
        ("arts_history", "The painting Guernica was created by Pablo", " Picasso"),
        ("arts_history", "The sculpture David in Florence was carved by", " Michelangelo"),
        ("arts_history", "The Ninth Symphony was composed by Ludwig van", " Beethoven"),
        ("arts_history", "The opera The Magic Flute was composed by Wolfgang Amadeus", " Mozart"),
        ("arts_history", "The Four Seasons violin concertos were composed by Antonio", " Vivaldi"),
        ("arts_history", "The Magna Carta was signed in the year", " 1215"),
        ("arts_history", "The Berlin Wall fell in the year", " 1989"),
        ("arts_history", "The first Apollo moon landing took place in the year", " 1969"),
        ("arts_history", "The printing press with movable type in Europe was invented by Johannes", " Gutenberg"),
    ]
    test_longtail_60 = [
        {"rel": rel, "entity": f"lt_{i}", "prompt": pr, "answer": ans}
        for i, (rel, pr, ans) in enumerate(longtail_pairs)
    ]

    cal_encyclopedia_40 = [
        "The Roman Empire reached its greatest territorial extent under Emperor Trajan in 117 AD.",
        "The Silk Road connected Chang'an in China with Mediterranean ports through Central Asia.",
        "Mount Fuji is an active stratovolcano located on the Japanese island of Honshu.",
        "The Danube flows through ten European countries before emptying into the Black Sea.",
        "The Renaissance began in Florence during the fourteenth century under Medici patronage.",
        "Antarctica contains roughly seventy percent of Earth's fresh water locked in glacial ice.",
        "The Rosetta Stone enabled Jean-Francois Champollion to decipher Egyptian hieroglyphs in 1822.",
        "The Great Barrier Reef stretches over two thousand kilometers off the coast of Queensland.",
        "Angkor Wat in Cambodia was originally constructed as a Hindu temple dedicated to Vishnu.",
        "The Library of Alexandria was one of the largest centers of scholarship in the ancient world.",
        "Timbuktu served as a celebrated center of Islamic scholarship in the Mali Empire.",
        "The Byzantine Empire preserved Roman law through the Corpus Juris Civilis of Justinian.",
        "The Galapagos Islands inspired Charles Darwin's theory of evolution by natural selection.",
        "Iceland sits directly atop the Mid-Atlantic Ridge where two tectonic plates diverge.",
        "The Atacama Desert in northern Chile is the driest non-polar desert on Earth.",
        "Lake Baikal in Siberia is the deepest freshwater lake in the world.",
        "The Suez Canal opened in 1869, linking the Mediterranean Sea to the Red Sea.",
        "The Panama Canal opened in 1914, connecting the Atlantic and Pacific Oceans.",
        "Venice was built on more than one hundred small islands in a lagoon in the Adriatic Sea.",
        "The Alhambra is a palace and fortress complex located in Granada, southern Spain.",
        "Kyoto served as the imperial capital of Japan for more than a thousand years.",
        "The Serengeti ecosystem in Tanzania is famous for its annual wildebeest migration.",
        "The Amazon rainforest produces a significant share of South America's atmospheric moisture.",
        "The Himalayan mountain range formed from the collision of the Indian and Eurasian plates.",
        "Pompeii was buried under volcanic ash when Mount Vesuvius erupted in 79 AD.",
        "The Ming Dynasty constructed most of the surviving stone sections of the Great Wall of China.",
        "The Treaty of Westphalia in 1648 ended the Thirty Years' War in Europe.",
        "The Industrial Revolution began in Great Britain during the late eighteenth century.",
        "The Wright brothers achieved powered controlled flight at Kitty Hawk in December 1903.",
        "Sputnik 1 became the first artificial Earth satellite when launched in October 1957.",
        "The Hubble Space Telescope was deployed into low Earth orbit in April 1990.",
        "Chlorophyll absorbs red and blue wavelengths of light while reflecting green.",
        "Hemoglobin is an iron-containing protein in red blood cells that transports oxygen.",
        "Plate tectonics explains earthquakes, volcanism, and mountain building across Earth's lithosphere.",
        "Superconductors exhibit zero electrical resistance below their critical transition temperature.",
        "The speed of sound in dry air at room temperature is about 343 meters per second.",
        "Quartz is composed of silicon dioxide arranged in a continuous crystalline framework.",
        "Tungsten has the highest melting point of any pure metallic element.",
        "Mercury is the only metallic element that is liquid at standard room temperature.",
        "The Ottoman Empire captured Constantinople in 1453 under Sultan Mehmed II.",
    ]

    return cal_core_60, test_core_60, test_longtail_60, cal_encyclopedia_40


# =============================================================================
# 2. Brand-New Synthetic Private Dossier (0% Pretraining Overlap!) + 2-Hop Math QA
# =============================================================================


def build_private_enterprise_dossier() -> dict[str, Any]:
    """Build a 24-project synthetic company dossier (~1,600 tokens) completely absent from pretraining.

    Returns:
      - `dossier_text`: structured factual briefing document.
      - `self_study_train_qa`: 72 single-hop training QA pairs (for Self-Study KV Cartridge training).
      - `heldout_direct_qa`: 24 held-out direct retrieval questions (unseen phrasings).
      - `heldout_multihop_qa`: 24 held-out 2-hop arithmetic/deduction questions NEVER seen in training!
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

    lines = [
        "# Meridian Labs Internal Project Registry (Confidential 2026)",
        "Use this exact registry to answer questions about Meridian Labs projects, leads, budgets, and teams.",
        "",
    ]
    for proj, lead, city, yr, q_bud, head, code, partner in records:
        lines.append(
            f"- Project {proj} (codename {code}): led by {lead} in {city}, launched in {yr}, "
            f"quarterly budget ${q_bud}, team of {head} engineers, partner lab {partner}."
        )
    dossier_text = "\n".join(lines) + "\n"

    # Self-study training QA pairs (3 single-hop questions per project = 72 train QA pairs)
    self_study_train_qa: list[dict[str, str]] = []
    for proj, lead, city, yr, q_bud, head, code, partner in records:
        self_study_train_qa.append({
            "question": f"Who is the lead engineer for Project {proj}?",
            "answer": lead,
        })
        self_study_train_qa.append({
            "question": f"What is the quarterly budget and team size of Project {proj}?",
            "answer": f"${q_bud} with {head} engineers",
        })
        self_study_train_qa.append({
            "question": f"Where is Project {proj} (codename {code}) located and which partner lab does it work with?",
            "answer": f"{city} with partner lab {partner} (launched {yr})",
        })

    # Held-out direct retrieval questions (24 items, reversed/unseen lookup direction!)
    heldout_direct_qa: list[dict[str, str]] = []
    for i, (proj, lead, city, yr, q_bud, head, code, partner) in enumerate(records):
        if i % 3 == 0:
            heldout_direct_qa.append({
                "question": f"Which Meridian Labs project has codename {code}? Reply with just the project name.",
                "gold": proj,
                "type": "direct_string",
            })
        elif i % 3 == 1:
            heldout_direct_qa.append({
                "question": f"Which city hosts the project partnered with {partner}? Reply with just the city name.",
                "gold": city,
                "type": "direct_string",
            })
        else:
            heldout_direct_qa.append({
                "question": f"Who leads the Meridian Labs project based in {city}? Reply with just the full name.",
                "gold": lead,
                "type": "direct_string",
            })

    # Held-out 2-hop arithmetic & comparative reasoning questions (24 items, NEVER seen during training!)
    heldout_multihop_qa: list[dict[str, str]] = []
    for i, (proj, lead, city, yr, q_bud, head, code, partner) in enumerate(records):
        if i % 3 == 0:
            # 2-hop lookup + division: lead -> project -> quarterly budget / headcount
            per_eng = q_bud // head
            assert q_bud % head == 0, f"Non-integer per-engineer budget for {proj}"
            heldout_multihop_qa.append({
                "question": (
                    f"Find the Meridian Labs project led by {lead}. "
                    f"What is its quarterly budget per engineer in dollars? Put the final number in \\boxed{{}}."
                ),
                "gold": str(per_eng),
                "type": "multihop_math",
            })
        elif i % 3 == 1:
            # 2-hop lookup + annual budget multiplication: codename -> project -> 4 * quarterly budget
            annual = 4 * q_bud
            heldout_multihop_qa.append({
                "question": (
                    f"Find the Meridian Labs project with codename {code}. "
                    f"What is its total annual budget (4 quarters) in dollars? Put the final number in \\boxed{{}}."
                ),
                "gold": str(annual),
                "type": "multihop_math",
            })
        else:
            # 2-hop cross-project comparison: partner lab -> project A budget vs next project B budget!
            nxt = records[(i + 1) % len(records)]
            total_eng = head + nxt[5]
            heldout_multihop_qa.append({
                "question": (
                    f"What is the combined total number of engineers working on the project partnered with {partner} "
                    f"and the project based in {nxt[2]}? Put the final number in \\boxed{{}}."
                ),
                "gold": str(total_eng),
                "type": "multihop_math",
            })

    return {
        "dossier_text": dossier_text,
        "self_study_train_qa": self_study_train_qa,
        "heldout_direct_qa": heldout_direct_qa,
        "heldout_multihop_qa": heldout_multihop_qa,
    }


def build_world_facts_cartridge_text(items: list[dict[str, str]]) -> str:
    """Build a compact offline encyclopedia pack covering all held-out world facts (for Rescue Cartridge test)."""
    lines = ["# Concise World Reference Almanac", ""]
    for it in items:
        lines.append(f"- {it['prompt']}{it['answer']}.")
    return "\n".join(lines) + "\n"


# =============================================================================
# 3. Exact REAP (arXiv:2510.13999) & Novel Contrastive-REAP MoE Expert Scoring
# =============================================================================


def compute_moe_saliency_criteria(
    reason_reap: np.ndarray,  # (L, E) exact REAP mean g_j * ||f_j||_2 on reasoning CoT
    reason_freq: np.ndarray,  # (L, E) selection count on reasoning CoT
    trivia_reap: np.ndarray,  # (L, E) exact REAP mean g_j * ||f_j||_2 on world trivia
    trivia_freq: np.ndarray,  # (L, E) selection count on world trivia
    contrast_beta: float = 0.35,
) -> dict[str, np.ndarray]:
    """Compute the 4 MoE expert retention scores `(L, E)` for REAP vs. Contrastive-REAP stripping."""
    r_reap = np.asarray(reason_reap, dtype=np.float64)
    r_freq = np.asarray(reason_freq, dtype=np.float64)
    t_reap = np.asarray(trivia_reap, dtype=np.float64)
    t_freq = np.asarray(trivia_freq, dtype=np.float64)

    # 1. Trivia REAP (control: preserves world-knowledge experts!)
    # Small frequency tie-break ensures experts never selected on trivia score 0.0
    score_reap_trivia = t_reap * (t_freq > 0).astype(np.float64)

    # 2. Naive Reasoning Frequency baseline
    score_freq_reason = r_freq.copy()

    # 3. Exact REAP (arXiv:2510.13999) calibrated on on-policy reasoning CoT
    score_reap_reason = r_reap * (r_freq > 0).astype(np.float64)

    # 4. Novel Contrastive REAP: reward high reasoning saliency & log-frequency, penalize trivia-dominant experts!
    # Normalize per-layer so beta=0.35 has consistent scale across all 48 layers.
    t_scale = np.maximum(t_reap.mean(axis=1, keepdims=True), 1e-6)
    r_eff = score_reap_reason * np.power(1.0 + np.log1p(r_freq), 0.25)
    t_norm = score_reap_trivia / t_scale
    score_contrastive = r_eff / np.power(t_norm + 0.15, contrast_beta)

    return {
        "reap_trivia": score_reap_trivia.astype(np.float32),
        "freq_reasoning": score_freq_reason.astype(np.float32),
        "reap_reasoning": score_reap_reason.astype(np.float32),
        "contrastive_reap": score_contrastive.astype(np.float32),
    }


def select_kept_experts(scores: np.ndarray, prune_ratio: float, min_keep: int = 8) -> np.ndarray:
    """Return sorted integer array `(L, K_keep)` of kept expert indices per layer."""
    n_layers, n_experts = scores.shape
    keep_k = max(min_keep, int(round(n_experts * (1.0 - prune_ratio))))
    keep_k = min(keep_k, n_experts)
    kept = np.zeros((n_layers, keep_k), dtype=np.int32)
    for li in range(n_layers):
        # Stable deterministic top-k
        top_idx = np.argsort(-scores[li], kind="stable")[:keep_k]
        kept[li] = np.sort(top_idx)
    return kept


def compute_expert_overlap(reason_scores: np.ndarray, trivia_scores: np.ndarray) -> dict[str, Any]:
    """Measure top-50% and top-25% expert overlap between Reasoning and Trivia across early/mid/late layers."""
    n_layers, n_experts = reason_scores.shape
    out: dict[str, Any] = {}
    for frac_name, frac in (("top50", 0.50), ("top25", 0.25)):
        k = max(1, int(round(n_experts * frac)))
        overlaps: list[float] = []
        for li in range(n_layers):
            r_top = set(np.argsort(-reason_scores[li], kind="stable")[:k].tolist())
            t_top = set(np.argsort(-trivia_scores[li], kind="stable")[:k].tolist())
            overlaps.append(len(r_top & t_top) / float(k))
        t1 = n_layers // 3
        t2 = (2 * n_layers) // 3
        out[frac_name] = {
            "mean_all_layers": round(float(np.mean(overlaps)), 4),
            "early_layers": round(float(np.mean(overlaps[:t1])), 4),
            "mid_layers": round(float(np.mean(overlaps[t1:t2])), 4),
            "late_layers": round(float(np.mean(overlaps[t2:])), 4),
            "random_chance_baseline": frac,
        }
    return out
