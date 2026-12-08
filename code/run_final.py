"""Queue for the final experiments (resumable, priority-ordered).

    python code/run_final.py            # run everything (skips finished runs)
    python code/run_final.py --dry      # list the queue
    python code/run_final.py --smoke    # 1 epoch of every distinct config

Each run is one ``experiment.py`` call writing
results/final/runs/<split>/<config>_s<seed>.json.  The file name is derived from
the config, so a config listed by two analyses runs only once.  Progress goes to
results/final/STATUS.md (live) and results/final/queue.log; failures to
results/final/failed.txt.  ``report_final.py`` turns the JSONs into REPORT.md.

Analyses (priority order):
  A  hybrid with the Hepp bound        grouped, ex11-12, ex12-13
  B  physics-inspired features         grouped, ex11-12 (+ drop-one on grouped)
  C  extrapolation fixes               ex10-11, ex10-12, ex11-12, ex12-13
  then seeds 3-4 for everything.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "final")
BASE = "cycle+lap+rwse"
FULL = BASE + "+res+cut"
MODELS = ["sage", "gin"]


def cfg(features=BASE, resid="L", gfeat="", featnorm="none", pool="sum+mean", edge="none"):
    return dict(features=features, resid=resid, gfeat=gfeat, featnorm=featnorm, pool=pool,
                edge=edge)


A = [cfg(), cfg(resid="hepp"), cfg(gfeat="hepp"), cfg(FULL, "hepp", "phys"),
     cfg(FULL, "hepp", "phys+martin")]
B = [cfg("res"), cfg("cut"), cfg("res+cut"), cfg(BASE + "+res"), cfg(BASE + "+cut"), cfg(FULL),
     cfg(FULL, gfeat="phys"), cfg("res+cut", gfeat="phys")]
B_GINE = [cfg(BASE, edge="res"), cfg(FULL, edge="res")]
B_DROP = [cfg("+".join(b for b in FULL.split("+") if b != drop)) for drop in
          ["cycle", "lap", "rwse"]]
C = [cfg(resid="none"), cfg(), cfg(featnorm="global"), cfg(featnorm="perL"),
     cfg(featnorm="perL", pool="mean"), cfg(featnorm="perL", pool="sum"),
     cfg(featnorm="perL", pool="mean+logn"), cfg("rwse+res", featnorm="perL"),
     cfg(FULL, featnorm="perL"), cfg(FULL, "hepp", featnorm="perL"),
     cfg(FULL, "hepp", "phys", featnorm="perL")]


def jobs(seeds):
    """Yield (split, model, config, seed) in priority order."""
    for s in seeds:
        for split in ["grouped", "ex11-12", "ex12-13"]:
            for c in A:
                for m in MODELS:
                    yield split, m, c, s
        for split in ["grouped", "ex11-12"]:
            for c in B:
                for m in MODELS:
                    yield split, m, c, s
            for c in B_GINE:
                yield split, "gine", c, s
        for c in B_DROP:
            for m in MODELS:
                yield "grouped", m, c, s
        for split in ["ex10-11", "ex10-12", "ex11-12", "ex12-13"]:
            for c in C:
                for m in MODELS:
                    yield split, m, c, s


def name(m, c, s):
    g = c["gfeat"] or "nog"
    return (f"{m}_{c['features']}_r{c['resid']}_{g}_n{c['featnorm']}_p{c['pool']}"
            f"_e{c['edge']}_s{s}.json")


def command(split, m, c, s, out, epochs):
    return [sys.executable, "-W", "ignore", os.path.join(ROOT, "code", "experiment.py"),
            "--model", m, "--split", split, "--seed", str(s), "--epochs", str(epochs),
            "--out", out] + sum(([f"--{k}", v] for k, v in c.items() if v), [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", default="0,1,2;3,4", help="';' separates priority passes")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out_dir = os.path.join(OUT + ("_smoke" if args.smoke else ""))
    seeds = [0] if args.smoke else [int(x) for p in args.seeds.split(";") for x in p.split(",")]
    epochs = 1 if args.smoke else args.epochs

    queue, seen = [], set()
    for split, m, c, s in jobs(seeds):
        out = os.path.join(out_dir, "runs", split, name(m, c, s))
        if out not in seen:
            seen.add(out)
            queue.append((split, m, c, s, out))
    todo = [q for q in queue if not os.path.exists(q[-1])]
    print(f"{len(queue)} runs in queue, {len(todo)} to do")
    if args.dry:
        for q in todo:
            print(q[0], os.path.basename(q[-1]))
        return

    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "queue.log"), "a")
    t0, done, failed = time.time(), 0, 0

    def work(q):
        split, m, c, s, out = q
        os.makedirs(os.path.dirname(out), exist_ok=True)
        r = subprocess.run(command(split, m, c, s, out, epochs), capture_output=True, text=True)
        return q, r

    with ThreadPoolExecutor(args.jobs) as pool:
        futs = [pool.submit(work, q) for q in todo]
        for f in as_completed(futs):
            q, r = f.result()
            done += 1
            ok = r.returncode == 0
            failed += not ok
            line = (r.stdout.strip().splitlines() or ["?"])[-1] if ok else f"FAILED {q[-1]}"
            log.write(f"{time.strftime('%H:%M:%S')} [{q[0]}] {line}\n")
            log.flush()
            if not ok:
                with open(os.path.join(out_dir, "failed.txt"), "a") as fh:
                    fh.write(f"{q[-1]}\n{r.stderr[-3000:]}\n\n")
            el = time.time() - t0
            eta = el / done * (len(todo) - done)
            with open(os.path.join(out_dir, "STATUS.md"), "w") as fh:
                fh.write(f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                         f"- finished {done}/{len(todo)} ({failed} failed)\n"
                         f"- elapsed {el/3600:.2f} h, ETA {eta/3600:.2f} h\n"
                         f"- last: {line}\n")
    print(f"done: {done} runs, {failed} failed, {(time.time()-t0)/3600:.2f} h")


if __name__ == "__main__":
    main()
