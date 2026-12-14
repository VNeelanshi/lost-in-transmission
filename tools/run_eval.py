"""
Re-score demo chains (judge + all metrics) and evaluate against gold labels.
Usage: python -m tools.run_eval

Steps
-----
1. For every chain in data/demo_chains: run the judge, compute survival,
   anchor_survival, similarity and floor_similarity, write the result back.
2. If data/gold/labels.csv exists: compare judge verdicts to hand labels and
   report accuracy, Cohen's kappa, confusion matrix, per-class counts, and
   judge vs. anchor_survival agreement on anchored facts.
"""
import csv
import json
from pathlib import Path

from lit.judge import judge_chain
from lit.metrics import (
    anchor_match,
    compute_floor_similarity,
    compute_similarity,
    compute_survival,
    gap_flag,
)
from lit.schemas import Chain

DEMO_DIR = Path("data/demo_chains")
LABELS_CSV = Path("data/gold/labels.csv")
CLASSES = ["preserved", "distorted", "lost"]


# ---------------------------------------------------------------------------
# Rescore
# ---------------------------------------------------------------------------

def _rescore_all() -> dict[str, Chain]:
    chains: dict[str, Chain] = {}
    for path in sorted(DEMO_DIR.glob("*.json")):
        chain = Chain.model_validate_json(path.read_text())
        print(f"Judging {chain.id} ...")
        chain = judge_chain(chain)
        chain = compute_survival(chain)
        chain = compute_similarity(chain)
        chain = compute_floor_similarity(chain)
        path.write_text(chain.model_dump_json(indent=2))
        chains[chain.id] = chain

        # Per-chain summary table
        print(f"  {'hop':>3s}  {'sim':>6s}  {'surv':>6s}  {'anch':>6s}  gap?")
        for hop in chain.hops:
            if hop.hop == 0:
                continue
            flag = " *" if gap_flag(hop) else ""
            surv_s = f"{hop.survival:.3f}" if hop.survival is not None else "    —"
            anch_s = f"{hop.anchor_survival:.3f}" if hop.anchor_survival is not None else "    —"
            print(f"  {hop.hop:>3d}  {hop.similarity:.3f}  {surv_s}  {anch_s}{flag}")
        fl = chain.floor_similarity
        print(f"  floor_similarity = {fl:.3f}\n" if fl is not None else "")
    return chains


# ---------------------------------------------------------------------------
# Eval against gold labels
# ---------------------------------------------------------------------------

def _load_gold() -> list[tuple[str, int, str, str]]:
    with open(LABELS_CSV, newline="") as f:
        return [(r["chain_id"], int(r["hop"]), r["fact_id"], r["label"]) for r in csv.DictReader(f)]


def _run_eval(chains: dict[str, Chain]) -> None:
    gold = _load_gold()
    if not gold:
        print("Gold labels file is empty.")
        return

    true_labels: list[str] = []
    judge_labels: list[str] = []
    anchor_rows: list[tuple[bool, str, str]] = []  # (anchor_hit, judge_verdict, true_label)

    for chain_id, hop_num, fact_id, true_label in gold:
        chain = chains.get(chain_id)
        if chain is None:
            continue
        hop_result = next((h for h in chain.hops if h.hop == hop_num), None)
        if hop_result is None:
            continue
        judge_verdict = hop_result.verdicts.get(fact_id)
        if judge_verdict is None:
            continue
        true_labels.append(true_label)
        judge_labels.append(judge_verdict)
        fact = next((f for f in chain.facts if f.id == fact_id), None)
        if fact and fact.anchor is not None:
            anchor_rows.append((anchor_match(fact.anchor, hop_result.text), judge_verdict, true_label))

    n = len(true_labels)
    if n == 0:
        print("No matching judge verdicts found. Were the chains rescored?")
        return

    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

    acc = accuracy_score(true_labels, judge_labels)
    kappa = cohen_kappa_score(true_labels, judge_labels, labels=CLASSES)
    cm = confusion_matrix(true_labels, judge_labels, labels=CLASSES)

    print(f"{'=' * 55}")
    print(f"Eval: {n} matched gold pairs")
    print(f"{'=' * 55}")
    print(f"Accuracy : {acc:.3f}")
    print(f"Kappa    : {kappa:.3f}")

    print(f"\nConfusion matrix (rows = true, cols = predicted)")
    print(f"{'':14s}" + "".join(f"{c:>12s}" for c in CLASSES))
    for cls, row in zip(CLASSES, cm):
        print(f"{cls:14s}" + "".join(f"{v:>12d}" for v in row))

    print("\nPer-class (gold / judge-correct):")
    for cls in CLASSES:
        total = sum(1 for l in true_labels if l == cls)
        correct = sum(1 for t, j in zip(true_labels, judge_labels) if t == cls and j == cls)
        pct = f"{correct / total * 100:.0f}%" if total > 0 else "—"
        print(f"  {cls:12s}: {total:2d} gold, {correct:2d} correct ({pct})")

    if anchor_rows:
        print(f"\nJudge vs anchor_survival ({len(anchor_rows)} anchored gold items):")
        print(f"{'':16s}" + "".join(f"{c:>12s}" for c in CLASSES))
        for hit_val, label in [(True, "anchor found"), (False, "anchor gone")]:
            subset = [(j, t) for am, j, t in anchor_rows if am is hit_val]
            counts = [sum(1 for j, _ in subset if j == cls) for cls in CLASSES]
            print(f"{label:16s}" + "".join(f"{v:>12d}" for v in counts))
        # Binary agreement: anchor_hit ↔ judge=preserved
        agree = sum(
            1 for am, j, _ in anchor_rows
            if (am and j == "preserved") or (not am and j != "preserved")
        )
        print(
            f"\nBinary agreement (anchor_found↔preserved, anchor_gone↔other): "
            f"{agree}/{len(anchor_rows)} = {agree / len(anchor_rows):.3f}"
        )


def main() -> None:
    chains = _rescore_all()
    if not LABELS_CSV.exists():
        print("No gold labels found. Run python -m tools.label to create them.")
        return
    _run_eval(chains)


if __name__ == "__main__":
    main()
