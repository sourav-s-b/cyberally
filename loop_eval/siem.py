"""Import or query the isolated SQLite SIEM from an evaluator artifact."""
import argparse
import json
from pathlib import Path

from loop_eval.soc import FILTERS, Store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--ingest", type=Path, help="One SOC event per NDJSON line")
    parser.add_argument("--incidents", action="store_true")
    for key in sorted(FILTERS):
        parser.add_argument("--" + key.replace("_", "-"))
    args = parser.parse_args()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    store = Store(args.db)
    if args.ingest:
        with args.ingest.open(encoding="utf-8") as stream:
            print(json.dumps({"inserted": store.ingest(json.loads(line) for line in stream
                                                      if line.strip())}))
    else:
        filters = {key: getattr(args, key) for key in FILTERS if getattr(args, key)}
        print(json.dumps(store.search(incidents=args.incidents, **filters), indent=2))


if __name__ == "__main__":
    main()
