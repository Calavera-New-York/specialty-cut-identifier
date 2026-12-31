#!/usr/bin/env python3
"""Export stones of the given shapes from the catalogue API to a JSONL file.

Environment: CATALOG_API_URL, CATALOG_API_KEY.

The export walks each feed in bounded price bands (price_min..price_max),
which keeps every request small, and halves a band whenever a request fails.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

LIMIT = 100


def fetch(base, key, params, retries=3):
    url = f"{base}/v2/diamonds?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"x-api-key": key})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(2 ** attempt)
    return None


def export(base, key, feed, shapes, out, seen, lo, top):
    width, n = 50.0, 0
    while lo < top:
        hi = min(top, lo + width)
        rows, page, failed = [], 1, False
        while True:
            params = {"feed": feed, "shape": shapes, "limit": LIMIT, "page": page,
                      "price_min": lo, "price_max": hi}
            got = fetch(base, key, params)
            if got is None:
                failed = True
                break
            batch = got.get("data") or []
            rows += batch
            if len(batch) < LIMIT:
                break
            page += 1
        if failed:
            if width < 0.02:
                raise SystemExit(f"{feed}: band {lo}..{hi} keeps failing")
            width /= 2
            continue
        for r in rows:
            if r["id"] not in seen:
                seen.add(r["id"])
                out.write(json.dumps(r, separators=(",", ":")) + "\n")
                n += 1
        out.flush()
        print(f"{feed}: +{len(rows)} in {lo:.2f}..{hi:.2f}, {n} new", file=sys.stderr)
        lo = hi  # bounds are inclusive; the overlap is deduplicated by id
        if len(rows) < LIMIT:
            width *= 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--feeds", required=True, help="comma-separated feed names")
    ap.add_argument("--shapes", default="OTHER", help="comma-separated shape values")
    ap.add_argument("--out", default="data/stones.jsonl")
    ap.add_argument("--max-price", type=float, default=5e6)
    ap.add_argument("--resume", action="store_true",
                    help="append to --out, continuing each feed from its highest exported price")
    a = ap.parse_args()
    base = os.environ["CATALOG_API_URL"].rstrip("/")
    key = os.environ["CATALOG_API_KEY"]
    seen, start = set(), {}
    if a.resume and os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            seen.add(r["id"])
            start[r["feed"]] = max(start.get(r["feed"], 0.0), r.get("retailPrice") or 0.0)
    with open(a.out, "a" if a.resume else "w") as out:
        for feed in a.feeds.split(","):
            export(base, key, feed, a.shapes, out, seen, start.get(feed, 0.0), a.max_price)
    print(f"{len(seen)} stones in {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
