"""Command line: classify photos, or a whole catalogue export."""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time

from .classifier import Classifier, fetch, load_image


def cmd_classify(a):
    clf = Classifier(a.model)
    for src in a.photos:
        out = clf.classify(src)
        out["photo"] = src
        print(json.dumps(out))


def cmd_run(a):
    """stones JSONL (id, imageUrl, ...) -> results JSONL. Incremental.

    A stone is skipped when the output already has a result for the same id,
    the same photo URL and the same model version, so the command can follow
    every catalogue sync and only pays for new or changed stones.
    """
    clf = Classifier(a.model)
    done = {}
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done[r["id"]] = (r.get("photo"), r.get("model"))
    todo = []
    for line in open(a.stones):
        s = json.loads(line)
        url = s.get(a.url_field)
        if done.get(s["id"]) == (url, clf.version) and not a.force:
            continue
        todo.append((s["id"], url))
    if a.max:
        todo = todo[:a.max]
    print(f"{len(todo)} stones to classify, {len(done)} already done", file=sys.stderr)

    def get(job):
        sid, url = job
        if not url:
            return sid, url, None, "no_photo"
        try:
            return sid, url, load_image(fetch(url)).convert("RGB"), None
        except Exception as e:   # one bad photo costs one stone, not the run
            return sid, url, None, f"photo_error: {type(e).__name__}"

    t0, n = time.time(), 0
    with open(a.out, "a") as out, cf.ThreadPoolExecutor(a.workers) as ex:
        batch = []

        def flush():
            results = clf.classify_many([im for _, _, im in batch])
            for (sid, url, _), res in zip(batch, results):
                res.update(id=sid, photo=url)
                out.write(json.dumps(res) + "\n")
            out.flush()
            batch.clear()

        for sid, url, im, err in ex.map(get, todo):
            n += 1
            if err:
                out.write(json.dumps({"id": sid, "photo": url, "status": "review", "reasons": [err],
                                      "category": None, "label": None, "model": clf.version}) + "\n")
                continue
            batch.append((sid, url, im))
            if len(batch) == a.batch:
                flush()
            if n % 200 == 0:
                print(f"{n}/{len(todo)}  {n / (time.time() - t0):.1f} stones/s", file=sys.stderr)
        if batch:
            flush()
    print(f"done: {n} stones in {time.time() - t0:.0f}s", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(prog="specialty-cut", description=__doc__)
    ap.add_argument("--model", default=os.environ.get("SPECIALTY_CUT_MODEL") or
                    os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("classify", help="classify photos (paths or URLs), one JSON line each")
    c.add_argument("photos", nargs="+")
    c.set_defaults(fn=cmd_classify)
    r = sub.add_parser("run", help="classify every stone in a JSONL export, incrementally")
    r.add_argument("--stones", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--url-field", default="imageUrl")
    r.add_argument("--workers", type=int, default=16, help="parallel photo downloads")
    r.add_argument("--batch", type=int, default=16)
    r.add_argument("--max", type=int, default=0)
    r.add_argument("--force", action="store_true", help="re-classify stones already in --out")
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
