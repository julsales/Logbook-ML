#!/usr/bin/env python3
"""Download maritaca-ai/enem from the Hugging Face datasets server as JSONL.

Writes one <config>.jsonl per dataset config (one per ENEM edition) into the
output directory, ready for `logbook-ml enem-import -dir <out>`.

Usage: python3 scripts/fetch-enem-dataset.py [--out data/enem]
Copy of scripts/fetch-enem-dataset.py from julsales/Logbook; keep both in sync.
Only the Python standard library is used.
"""

import argparse
import json
import os
import pathlib
import tempfile
import time
import urllib.parse
import urllib.request

DATASET = "maritaca-ai/enem"
API = "https://datasets-server.huggingface.co"
PAGE = 100


def get_json(path, **params):
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.load(response)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("unreachable")


def fetch_split(config, split):
    offset = 0
    while True:
        page = get_json("rows", dataset=DATASET, config=config, split=split, offset=offset, length=PAGE)
        rows = page.get("rows", [])
        for item in rows:
            yield item["row"]
        offset += len(rows)
        if not rows or offset >= page.get("num_rows_total", offset):
            return


def write_split(target, config, rows):
    """Write rows to target atomically: a failed download never truncates or
    replaces a previous complete file. Each run writes its own uniquely named
    .part file (not *.jsonl), so concurrent downloads never share one."""
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=target.parent, prefix=target.name + ".", suffix=".part", delete=False
    )
    partial = pathlib.Path(handle.name)
    count = 0
    try:
        with handle:
            for row in rows:
                row.setdefault("exam", config)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
        os.replace(partial, target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/enem", help="output directory")
    args = parser.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = get_json("splits", dataset=DATASET).get("splits", [])
    if not splits:
        raise SystemExit(f"no splits found for {DATASET}")

    for entry in splits:
        config, split = entry["config"], entry["split"]
        name = config if split in ("train", "test") else f"{config}-{split}"
        target = out / f"{name}.jsonl"
        count = write_split(target, config, fetch_split(config, split))
        print(f"{target}: {count} rows")


if __name__ == "__main__":
    main()
