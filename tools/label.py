"""
Gold-set labelling tool.
Usage: python -m tools.label
Keys: p=preserved  d=distorted  l=lost  u=undo  q=quit
Autosaves to data/gold/labels.csv; resumes where you stopped.
"""
import csv
import json
import os
import random
import sys
import textwrap
from pathlib import Path

SEED = 42
STRATA = [
    (list(range(1, 4)), 8),   # hops 1-3 → 8 samples
    (list(range(4, 7)), 8),   # hops 4-6 → 8 samples
    (list(range(7, 9)), 9),   # hops 7-8 → 9 samples
]
DEMO_DIR = Path("data/demo_chains")
GOLD_DIR = Path("data/gold")
LABELS_CSV = GOLD_DIR / "labels.csv"
CSV_FIELDS = ["chain_id", "hop", "fact_id", "label"]


def load_chains():
    return [json.loads(p.read_text()) for p in sorted(DEMO_DIR.glob("*.json"))]


def build_sample(chains, seed=SEED):
    """Return the fixed 25-item gold set, stratified by hop range then shuffled."""
    rng = random.Random(seed)
    all_items = []
    for hop_range, count in STRATA:
        pool = []
        for chain in chains:
            hop_map = {h["hop"]: h["text"] for h in chain["hops"]}
            for hop_num in hop_range:
                if hop_num not in hop_map:
                    continue
                for fact in chain["facts"]:
                    pool.append({
                        "chain_id": chain["id"],
                        "hop": hop_num,
                        "fact_id": fact["id"],
                        "fact_text": fact["text"],
                        "hop_text": hop_map[hop_num],
                    })
        all_items.extend(rng.sample(pool, min(count, len(pool))))
    rng.shuffle(all_items)
    return all_items


def load_labels():
    if not LABELS_CSV.exists():
        return {}
    with open(LABELS_CSV, newline="") as f:
        return {
            (r["chain_id"], int(r["hop"]), r["fact_id"]): r["label"]
            for r in csv.DictReader(f)
        }


def append_label(chain_id, hop, fact_id, label):
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not LABELS_CSV.exists()
    with open(LABELS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow({"chain_id": chain_id, "hop": hop, "fact_id": fact_id, "label": label})


def pop_label():
    """Remove the last row from labels.csv. Returns True if something was removed."""
    if not LABELS_CSV.exists():
        return False
    with open(LABELS_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return False
    rows.pop()
    with open(LABELS_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return True


def get_key():
    if sys.platform == "win32":
        import msvcrt
        while True:
            ch = msvcrt.getch()
            # Arrow keys and other special keys send 0x00 or 0xe0 as a prefix byte;
            # consume the follow-up byte and loop so we only act on printable keys.
            if ch in (b"\x00", b"\xe0"):
                msvcrt.getch()
                continue
            try:
                return ch.decode("utf-8").lower()
            except UnicodeDecodeError:
                continue
    else:
        import tty
        import termios
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            return sys.stdin.read(1).lower()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _wrap(text, width=68, indent="  "):
    return textwrap.fill(text, width=width, initial_indent=indent, subsequent_indent=indent)


def _render(item, idx, total):
    os.system("cls" if os.name == "nt" else "clear")
    print(f"Lost in Transmission — Label  [{idx + 1} / {total}]")
    print(f"chain={item['chain_id']}  hop={item['hop']}  fact={item['fact_id']}")
    print("─" * 70)
    print("\nFACT:")
    print(_wrap(item["fact_text"]))
    print(f"\nHOP {item['hop']} TEXT:")
    print(_wrap(item["hop_text"]))
    print("\n" + "─" * 70)
    print("[p] preserved   [d] distorted   [l] lost   [u] undo   [q] quit")


_LABEL_MAP = {"p": "preserved", "d": "distorted", "l": "lost"}


def main():
    chains = load_chains()
    if not chains:
        print("No demo chains found in data/demo_chains/. Run tools/make_demo_chains.py first.")
        return

    sample = build_sample(chains)
    existing = load_labels()

    # Advance past already-labeled items (sample is always presented in fixed order).
    idx = 0
    for item in sample:
        if (item["chain_id"], item["hop"], item["fact_id"]) in existing:
            idx += 1
        else:
            break

    if idx >= len(sample):
        print(f"All {len(sample)} items already labeled. Labels in {LABELS_CSV}.")
        return

    if idx > 0:
        print(f"Resuming from item {idx + 1}/{len(sample)} ({idx} already labeled).")
    else:
        print(f"Starting label session: {len(sample)} items to label.")
    print("Keys: [p] preserved  [d] distorted  [l] lost  [u] undo  [q] quit")
    input("\nPress Enter to start...")

    while 0 <= idx < len(sample):
        item = sample[idx]
        _render(item, idx, len(sample))

        while True:
            ch = get_key()
            if ch in _LABEL_MAP:
                append_label(item["chain_id"], item["hop"], item["fact_id"], _LABEL_MAP[ch])
                idx += 1
                break
            elif ch == "u":
                if idx > 0 and pop_label():
                    idx -= 1
                break
            elif ch == "q":
                print(f"\n\nSaved. Resume anytime with: python -m tools.label")
                return

    os.system("cls" if os.name == "nt" else "clear")
    print(f"Done! All {len(sample)} items labeled.")
    print(f"Labels saved to {LABELS_CSV}")
    print("Run python -m tools.run_eval to evaluate the judge.")


if __name__ == "__main__":
    main()
