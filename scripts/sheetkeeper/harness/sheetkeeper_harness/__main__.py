"""CLI entry point: python3 -m sheetkeeper_harness <records.json> [options]."""

from .harness import main

if __name__ == "__main__":
    raise SystemExit(main())
