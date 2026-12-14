"""Generate demo chains from data/inputs/*.txt.

Usage: python -m tools.make_demo_chains
Requires a valid LLM_API_KEY in .env or environment.
"""

import pathlib

from lit.chain import run_chain
from lit.extract import extract_facts
from lit.metrics import compute_floor_similarity, compute_similarity

INPUTS_DIR = pathlib.Path("data/inputs")
OUTPUT_DIR = pathlib.Path("data/demo_chains")

# SPEC: raise to 1.0 to get more drift (target hop-8 similarity ≤ 0.90).
_HOP_TEMPERATURE = 1.0


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    input_files = sorted(INPUTS_DIR.glob("*.txt"))
    if not input_files:
        print("No .txt files found in data/inputs/")
        return

    for input_file in input_files:
        chain_id = input_file.stem
        text = input_file.read_text(encoding="utf-8").strip()
        print(f"\n=== {chain_id} ===")
        print(f"Input ({len(text.split())} words)")

        print("Extracting facts...")
        facts_list = extract_facts(text)
        print(f"  {len(facts_list.facts)} facts extracted")

        print(f"Running 8-hop chain (temperature={_HOP_TEMPERATURE})...")
        chain = run_chain(text, facts_list.facts, chain_id=chain_id, temperature=_HOP_TEMPERATURE)
        print(f"  {len(chain.hops) - 1} hops completed")

        print("Computing similarity...")
        chain = compute_similarity(chain)
        chain = compute_floor_similarity(chain)

        hop8_sim = chain.hops[-1].similarity
        floor_sim = chain.floor_similarity
        print(f"  Hop-8 similarity to original: {hop8_sim:.4f}")
        print(f"  Floor similarity:              {floor_sim:.4f}")
        if hop8_sim is not None and hop8_sim > 0.90:
            print("  WARNING: hop-8 similarity > 0.90 — chain may be too gentle")

        out_file = OUTPUT_DIR / f"{chain_id}.json"
        out_file.write_text(chain.model_dump_json(indent=2), encoding="utf-8")
        print(f"  Saved → {out_file}")


if __name__ == "__main__":
    main()
