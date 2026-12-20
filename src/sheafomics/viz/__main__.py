"""``python -m sheafomics.viz``: ``check`` (back-ends), ``demo OUTDIR`` (synthetic data), ``report CONFIG OUTDIR`` (your data)."""
from __future__ import annotations

import argparse
import sys
import warnings

from . import __version__, available_backends


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sheafomics.viz", description="sheafomics visualisation helpers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="show which plotting back-ends are installed")
    d = sub.add_parser("demo", help="run a synthetic comparison and write every figure into OUTDIR")
    d.add_argument("outdir")
    d.add_argument("--samples", type=int, default=80, help="samples per group (default 80)")
    d.add_argument("--perm", type=int, default=100, help="permutations (default 100)")
    r = sub.add_parser("report", help="run a sheafomics config as `sheafomics run` does; write every figure into OUTDIR")
    r.add_argument("config")
    r.add_argument("outdir")
    r.add_argument("--no-null", action="store_true", help="do not keep the permutation nulls (no null figure, less memory)")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        have = available_backends()
        print(f"sheafomics.viz {__version__}; back-ends installed: {', '.join(have) or 'none'}")
        if not have:
            print("install with: pip install 'sheafomics[viz]'   (tables and statistics work without them)")
        return 0
    warnings.simplefilter("ignore")
    if "matplotlib" in available_backends():
        import matplotlib
        matplotlib.use("Agg")
    from .. import compare_groups, simulate_apoptosis
    from .report import write_viz_report
    if a.cmd == "report":
        from ..config import load_config, prepare
        cfg, data, sheaf = prepare(load_config(a.config))
        c = cfg["compare"]                                     # the same arguments as sheafomics.config.run_config
        res = compare_groups(sheaf, data, reference=c["reference"], rule=cfg["weights"]["rule"], corr=cfg["weights"]["corr"],
                             n_perm=int(c["permutations"]), seed=int(c["seed"]), relation_tests=bool(c["relation_tests"]),
                             center=c["center"], keep_null=not a.no_null)
        rep = write_viz_report(a.outdir, res, sheaf, data)
        print(f"wrote {len(rep.figures)} figures to {rep.outdir} (open {rep.index.name})")
        for k, v in rep.skipped.items():
            print(f"  not drawn: {k}: {v}")
        return 0
    study = simulate_apoptosis(m=a.samples, seed=1)
    data, _ = study.data.standardise()
    sheaf = study.sheaf()
    res = compare_groups(sheaf, data, reference="Normal", n_perm=a.perm, seed=0)
    rep = write_viz_report(a.outdir, res, sheaf, data)
    print(f"wrote {len(rep.figures)} figures to {rep.outdir} (open {rep.index.name})")
    for k, v in rep.skipped.items():
        print(f"  not drawn: {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
