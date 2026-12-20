"""Command line: ``sheafomics run|scan|modules|check|example``."""
from __future__ import annotations

import argparse
import sys

from . import __version__


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sheafomics", description="Graph and sheaf Laplacians for gene networks")
    ap.add_argument("--version", action="version", version=f"sheafomics {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a comparison from a config file and write a report")
    r.add_argument("config"); r.add_argument("--out", help="output folder (overrides the config)")
    sc = sub.add_parser("scan", help="threshold-free comparison over a density scan (uses the config's 'scan' section)")
    sc.add_argument("config"); sc.add_argument("--out", help="output folder (overrides the config)")
    mo = sub.add_parser("modules", help="WGCNA-style modules, eigengenes and module-trait correlations")
    mo.add_argument("config"); mo.add_argument("--out", help="output folder (overrides the config)")
    c = sub.add_parser("check", help="validate a config and its input files without running the test")
    c.add_argument("config")
    e = sub.add_parser("example", help="write a synthetic example study and a ready-to-run config")
    e.add_argument("outdir"); e.add_argument("--samples", type=int, default=100)
    e.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if getattr(args, "out", None) and args.cmd in ("run", "scan", "modules"):
        args.out = str(__import__("pathlib").Path(args.out).resolve())     # relative to the current directory

    try:
        if args.cmd == "example":
            from .simulate import write_example
            cfg = write_example(args.outdir, m=args.samples, seed=args.seed)
            print(f"example written to {args.outdir}\nrun it with:  sheafomics run {cfg}")
            return 0
        from .config import load_config, prepare, run_config, run_scan
        if args.cmd == "check":
            cfg, data, sheaf = prepare(load_config(args.config))
            print(f"OK: {data.n_samples} samples, groups {data.groups.value_counts().to_dict()}")
            print(f"    {len(data.stalks)} nodes, {len(sheaf.coords)} coordinates, {len(sheaf.labels)} relations")
            print(f"    layers per node: { {n: len(l) for n, l in list(data.stalks.items())[:8]} }"
                  f"{' ...' if len(data.stalks) > 8 else ''}")
            from .diagnostics import diagnose
            notes = diagnose(data, sheaf)
            print("    data checks: " + ("no concerns" if not notes else ""))
            for n in notes:
                print("      - " + n)
            return 0
        if args.cmd == "modules":
            from .config import run_modules
            out = run_modules(args.config, outdir=args.out)
            print(f"{int((out.labels > 0).sum())} of {len(out.labels)} genes in {int((out.labels.value_counts().index > 0).sum())} modules")
            print(out.trait_table[out.trait_table["q"] < 0.05].round(4).to_string(index=False) or "no significant module-trait pairs")
            if out.outdir:
                print(f"\nmodules report written to {out.outdir}")
            return 0
        if args.cmd == "scan":
            out = run_scan(args.config, outdir=args.out)
            print(f"{out.result.reference} vs {out.result.other}\n")
            print(out.result.stats.round(4).to_string(index=False))
            if out.outdir:
                print(f"\nscan report written to {out.outdir}")
            return 0
        out = run_config(args.config, outdir=args.out)
        print(out.result.summary())
        if out.outdir:
            print(f"\nreport written to {out.outdir}")
        return 0
    except (ValueError, FileNotFoundError, ImportError, KeyError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
