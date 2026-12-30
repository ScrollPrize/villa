"""CLI entry point."""

import argparse
from pathlib import Path

from .core.orchestrator import SheetKeeper


def main():
    p = argparse.ArgumentParser(description="SheetKeeper Orchestrator")
    p.add_argument("--volume", required=True, help="Path to the tifxyz surface directory")
    p.add_argument("--seed", nargs=3, type=float, required=True, help="X Y Z seed")
    p.add_argument("--reviewed", nargs=3, type=float, help="Reviewed center X Y Z")
    p.add_argument("--decisions", help="JSONL file of prior operator decisions")
    p.add_argument("--out", default="proposal", help="Output directory")
    args = p.parse_args()

    sk = SheetKeeper(args.volume, args.decisions)
    seed = tuple(args.seed)
    reviewed = tuple(args.reviewed) if args.reviewed else None
    result = sk.run(seed, reviewed, args.out)
    print(f"Wrote proposal to {args.out}/")
    print(f"Interventions required: {result['intervention_count']}")
    print(f"Still-human sites: {len(result['still_human_sites'])}")
    area = result["pre_accepted_area_cm2"]
    print(f"Pre-accepted area: {area:.2f} cm²" if area is not None
          else "Pre-accepted area: n/a (no voxel scale in input metadata)")


if __name__ == "__main__":
    main()
