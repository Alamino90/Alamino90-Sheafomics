"""Directed edge flow with a known gradient/curl/harmonic split, recovered by the Hodge decomposition."""
from sheafomics import betti, hodge_decompose, simulate_edge_flow

cx, flow, truth = simulate_edge_flow(n=14, seed=1)
print("genes %d, edges %d, triangles %d, betti %s" % (cx.n, cx.n_edges, cx.n_tris, betti(cx)))
rec = hodge_decompose(cx, flow, solver="auto")["fractions"]
for k in truth:
    print(f"{k:9s} true {truth[k]:.3f}  recovered {rec[k]:.3f}")
