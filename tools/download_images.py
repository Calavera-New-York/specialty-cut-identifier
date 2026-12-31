#!/usr/bin/env python3
"""Download the still photo of every stone in a JSONL export to <dir>/<id>.jpg."""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import urllib.request


def get(job):
    url, path = job
    if os.path.exists(path):
        return "have"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read()
        if len(body) < 500:
            return "empty"
        with open(path + ".part", "wb") as f:
            f.write(body)
        os.replace(path + ".part", path)
        return "ok"
    except Exception as e:  # a missing photo costs one stone, not the run
        return f"err {type(e).__name__}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stones", default="data/stones.jsonl")
    ap.add_argument("--dir", default="data/img")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    jobs = []
    for line in open(a.stones):
        r = json.loads(line)
        if r.get("imageUrl"):
            jobs.append((r["imageUrl"], os.path.join(a.dir, r["id"] + ".jpg")))
    tally = {}
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for i, res in enumerate(ex.map(get, jobs), 1):
            tally[res] = tally.get(res, 0) + 1
            if i % 500 == 0:
                print(i, tally, file=sys.stderr)
    print(len(jobs), tally, file=sys.stderr)


if __name__ == "__main__":
    main()
