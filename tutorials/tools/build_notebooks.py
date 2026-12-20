#!/usr/bin/env python
"""Build the tutorial notebooks from their percent-format sources and execute them.

    python tools/build_notebooks.py            # build + execute every notebook in notebooks/
    python tools/build_notebooks.py 03 05      # only the notebooks whose file name starts with 03 or 05
    python tools/build_notebooks.py --no-exec  # write the notebooks without outputs (fast)

Sources live in ``tools/nb_src/NN_name.py`` and use the "percent" cell format::

    # %% [markdown]
    # Markdown text, every line prefixed with "# "
    # %%
    code = "goes here"

Why a custom runner? It needs only numpy / pandas / matplotlib (no Jupyter, no nbformat), executes the cells in one
shared namespace exactly as a kernel would, and stores real stdout, last-expression values (DataFrames as HTML) and
every Matplotlib figure as PNG in the notebook. A failing cell stops the build with the cell number and traceback,
so a notebook that is saved is a notebook that ran from top to bottom.
"""
from __future__ import annotations

import ast
import base64
import contextlib
import io
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tools" / "nb_src"
OUT = ROOT / "notebooks"


# ---------------------------------------------------------------------------------------------- parsing
def parse_percent(text: str) -> list[dict]:
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        body = buf[:]
        while body and not body[-1].strip():
            body.pop()
        while body and not body[0].strip():
            body.pop(0)
        if not body:
            return
        if kind == "markdown":
            lines = [(ln[2:] if ln.startswith("# ") else ln.lstrip("#")) for ln in body]
            cells.append({"cell_type": "markdown", "source": "\n".join(lines)})
        else:
            cells.append({"cell_type": "code", "source": "\n".join(body)})

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            buf = []
        else:
            buf.append(line)
    flush()
    return cells


# ---------------------------------------------------------------------------------------------- execution
def _lines(s: str) -> list[str]:
    parts = s.splitlines(keepends=True)
    return parts


def run_cells(cells: list[dict], workdir: Path) -> None:
    """Execute code cells in order inside one namespace; fill ``outputs`` / ``execution_count`` in place."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns: dict = {"__name__": "__main__"}
    old = os.getcwd()
    os.chdir(workdir)
    sys.path.insert(0, str(workdir))
    count = 0
    try:
        for idx, cell in enumerate(cells):
            if cell["cell_type"] != "code":
                continue
            count += 1
            cell["execution_count"] = count
            outs: list[dict] = []
            out, err = io.StringIO(), io.StringIO()
            t0 = time.time()
            result = None
            try:
                tree = ast.parse(cell["source"])
                last = None
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    last = ast.Expression(tree.body.pop().value)
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    exec(compile(tree, f"<cell {idx}>", "exec"), ns)
                    if last is not None:
                        result = eval(compile(last, f"<cell {idx}>", "eval"), ns)
            except Exception as exc:
                print(f"\nFAILED in cell {idx} (code cell #{count}):\n{cell['source']}\n", file=sys.stderr)
                traceback.print_exc()
                raise SystemExit(1) from exc
            if out.getvalue():
                outs.append({"output_type": "stream", "name": "stdout", "text": _lines(out.getvalue())})
            if err.getvalue().strip():
                outs.append({"output_type": "stream", "name": "stderr", "text": _lines(err.getvalue())})
            if result is not None and not hasattr(result, "savefig"):
                data = {"text/plain": _lines(repr(result))}
                if hasattr(result, "_repr_html_"):
                    try:
                        html = result._repr_html_()
                        if html:
                            data["text/html"] = _lines(html)
                    except Exception:
                        pass
                outs.append({"output_type": "execute_result", "execution_count": count, "data": data, "metadata": {}})
            for num in plt.get_fignums():
                fig = plt.figure(num)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", facecolor="white")
                outs.append({"output_type": "display_data", "metadata": {},
                             "data": {"image/png": base64.b64encode(buf.getvalue()).decode(),
                                      "text/plain": ["<Figure>"]}})
            plt.close("all")
            cell["outputs"] = outs
            print(f"    cell {idx:>3} ok  {time.time() - t0:5.1f}s  ({len(outs)} output(s))")
    finally:
        os.chdir(old)
        if str(workdir) in sys.path:
            sys.path.remove(str(workdir))


def to_ipynb(cells: list[dict], executed: bool) -> dict:
    nb_cells = []
    for c in cells:
        if c["cell_type"] == "markdown":
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": _lines(c["source"])})
        else:
            nb_cells.append({"cell_type": "code", "metadata": {},
                             "execution_count": c.get("execution_count") if executed else None,
                             "outputs": c.get("outputs", []) if executed else [], "source": _lines(c["source"])})
    return {"cells": nb_cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python", "version": "3.10"}},
            "nbformat": 4, "nbformat_minor": 4}


def main(argv: list[str]) -> int:
    execute = "--no-exec" not in argv
    wanted = [a for a in argv if not a.startswith("--")]
    sources = sorted(SRC.glob("*.py"))
    if wanted:
        sources = [p for p in sources if any(p.name.startswith(w) for w in wanted)]
    OUT.mkdir(exist_ok=True)
    for src in sources:
        print(f"[{src.name}]")
        cells = parse_percent(src.read_text(encoding="utf-8"))
        if execute:
            run_cells(cells, OUT)
        nb = to_ipynb(cells, execute)
        dest = OUT / (src.stem + ".ipynb")
        dest.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"  -> {dest.relative_to(ROOT)}  ({len(cells)} cells, {dest.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
