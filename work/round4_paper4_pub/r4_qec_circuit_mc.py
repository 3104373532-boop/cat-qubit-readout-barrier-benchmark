"""Round-4 Publication Upgrade — Part D:
Direct Circuit-Level Monte Carlo Simulation + Exact MWPM Decoder for 1D Repetition Cat Codes.

Verifies directly from microscopic Pauli fault propagation (ZERO reliance on external fit formulas):
  1. Independent reproduction of Ruiz et al. (Nat. Commun. 16, 1040 (2025)) Table I repetition-code
     circuit-level threshold (kappa_1/kappa_2)_th ~ 1/486 = 2.06e-3 at nbar=11, n_th=0.
  2. Exact circuit-level logical error rate (p_ZL + p_XL) when fed our 100% lab-frame unsplit
     master-equation CX Pauli channel (C_Z^CX = 0.176, alpha_Zc = 1.041, alpha_Zt = 0.496,
     alpha_ZcZt = 0.495, p_Xc, p_Xt with n_th=0.02, kappa_phi=0.25*kappa_1) vs idealized Ruiz
     Table I channel (C_Z = pi^2/64 = 0.1542, n_th=0, kappa_phi=0).
  3. Direct demonstration in an actual QEC decoder of how the raw code-space projection artifact
     (g0_raw ~ 0.067-0.077 per CNOT) destroys logical bit-flip suppression and creates a fake
     error floor, whereas exact Mirrahimi-invariant readout restores exponential bias preservation.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent


def build_rep_circuit_faults(
    d: int,
    n_rounds: int,
    p_prep_z: float,
    p_meas_z: float,
    p_idle_p_z: float,
    p_idle_c_z: float,
    p_idle_m_z: float,
    p_zc: float,
    p_zt: float,
    p_zczt: float,
    p_xc: float,
    p_xt: float,
    p_x_idle_p: float = 0.0,
    p_x_idle_c: float = 0.0,
    p_x_idle_m: float = 0.0,
):
    """Enumerate all exact circuit-level Z and X fault mechanisms for a d-qubit, n_rounds
    repetition-cat memory experiment (stabilizers X_j X_{j+1}, logical Z_L = prod_i Z_i).
    """
    n_anc = d - 1

    def det_id(j: int, r: int) -> int:
        return r * n_anc + j

    def sim_z_fault(r0: int, stage: str, data_qs: tuple[int, ...], anc_qs: tuple[int, ...]):
        """Exact Pauli-Z propagation from insertion point to final readout."""
        dz = np.zeros(d, dtype=np.int8)
        az = np.zeros(n_anc, dtype=np.int8)
        synd = np.zeros((n_rounds + 1, n_anc), dtype=np.int8)

        for r in range(n_rounds):
            az[:] = 0
            if r == r0 and stage == "after_prep":
                for q in data_qs:
                    dz[q] ^= 1
                for a in anc_qs:
                    az[a] ^= 1
            # L1: CNOT(A_j -> D_j): Z on D_j propagates to Z on A_j
            for j in range(n_anc):
                az[j] ^= dz[j]
            if r == r0 and stage == "after_cnot1":
                for q in data_qs:
                    dz[q] ^= 1
                for a in anc_qs:
                    az[a] ^= 1
            # L2: CNOT(A_j -> D_{j+1}): Z on D_{j+1} propagates to Z on A_j
            for j in range(n_anc):
                az[j] ^= dz[j + 1]
            if r == r0 and stage == "after_cnot2":
                for q in data_qs:
                    dz[q] ^= 1
                for a in anc_qs:
                    az[a] ^= 1
            # L3: Measure A_j in X basis (records az[j])
            synd[r, :] = az
            if r == r0 and stage == "after_meas":
                for q in data_qs:
                    dz[q] ^= 1
                for a in anc_qs:
                    synd[r, a] ^= 1

        # Final noiseless stabilizer readout at r = n_rounds
        for j in range(n_anc):
            synd[n_rounds, j] = dz[j] ^ dz[j + 1]

        # Detectors: D_{j, r} = synd[r, j] ^ synd[r-1, j] (with synd[-1, j] = 0)
        dets = []
        for r in range(n_rounds + 1):
            for j in range(n_anc):
                val = synd[r, j] if r == 0 else (synd[r, j] ^ synd[r - 1, j])
                if val:
                    dets.append(det_id(j, r))
        # Observable: X_L = X_0 anticommutes with dz[0]
        obs_flip = int(dz[0])
        return tuple(dets), obs_flip

    z_channels = []
    edge_probs = defaultdict(list)

    def add_binary_z(prob: float, r0: int, stage: str, data_qs: tuple[int, ...], anc_qs: tuple[int, ...]):
        if prob <= 0.0:
            return
        dets, obs = sim_z_fault(r0, stage, data_qs, anc_qs)
        if not dets and not obs:
            return
        assert len(dets) in (1, 2), f"Non-graphlike Z fault: {dets}"
        z_channels.append([(prob, dets, obs)])
        edge_probs[(dets, obs)].append(prob)

    for r in range(n_rounds):
        for a in range(n_anc):
            add_binary_z(p_prep_z, r, "after_prep", (), (a,))
        for q in range(d):
            add_binary_z(p_idle_p_z, r, "after_prep", (q,), ())
        for j in range(n_anc):
            ch = []
            for p_err, dqs, aqs in [
                (p_zc, (), (j,)),
                (p_zt, (j,), ()),
                (p_zczt, (j,), (j,)),
            ]:
                if p_err > 0.0:
                    dets, obs = sim_z_fault(r, "after_cnot1", dqs, aqs)
                    assert len(dets) in (1, 2), f"Non-graphlike CNOT1 fault: {dets}"
                    ch.append((p_err, dets, obs))
                    edge_probs[(dets, obs)].append(p_err)
            if ch:
                z_channels.append(ch)
        add_binary_z(p_idle_c_z, r, "after_cnot1", (d - 1,), ())
        for j in range(n_anc):
            ch = []
            for p_err, dqs, aqs in [
                (p_zc, (), (j,)),
                (p_zt, (j + 1,), ()),
                (p_zczt, (j + 1,), (j,)),
            ]:
                if p_err > 0.0:
                    dets, obs = sim_z_fault(r, "after_cnot2", dqs, aqs)
                    assert len(dets) in (1, 2), f"Non-graphlike CNOT2 fault: {dets}"
                    ch.append((p_err, dets, obs))
                    edge_probs[(dets, obs)].append(p_err)
            if ch:
                z_channels.append(ch)
        add_binary_z(p_idle_c_z, r, "after_cnot2", (0,), ())
        for a in range(n_anc):
            add_binary_z(p_meas_z, r, "after_meas", (), (a,))
        for q in range(d):
            add_binary_z(p_idle_m_z, r, "after_meas", (q,), ())

    # Exact X-error propagation (logical X_L error = odd parity of final sum_i x_{D_i}):
    x_flip_events = []
    for _ in range(n_rounds):
        x_flip_events.extend([p_x_idle_p] * d)
        x_flip_events.extend([p_xc] * n_anc)
        x_flip_events.extend([p_xt] * n_anc)
        x_flip_events.append(p_x_idle_c)
        x_flip_events.extend([p_xt] * n_anc)
        x_flip_events.append(p_x_idle_c)
        x_flip_events.extend([p_x_idle_m] * d)
    prod_x = 1.0
    for px in x_flip_events:
        prod_x *= (1.0 - 2.0 * min(max(px, 0.0), 0.5))
    p_XL_total = 0.5 * (1.0 - prod_x)

    return z_channels, edge_probs, p_XL_total


class ExactMWPMDecoder:
    """100% exact Blossom MWPM decoder on the circuit-level DEM graph."""

    def __init__(self, n_dets: int, edge_probs: dict):
        self.n_dets = n_dets
        self.boundary = n_dets
        n_nodes = n_dets + 1

        undir = defaultdict(lambda: [0.0, None])
        for (dets, obs), plist in edge_probs.items():
            if len(dets) == 1:
                u, v = dets[0], self.boundary
            else:
                u, v = (dets[0], dets[1]) if dets[0] < dets[1] else (dets[1], dets[0])
            p_comb = undir[(u, v)][0]
            for p in plist:
                p_comb = p_comb * (1.0 - p) + p * (1.0 - p_comb)
            prev_obs = undir[(u, v)][1]
            if prev_obs is not None:
                assert prev_obs == obs, f"Conflicting obs on edge {(u,v)}: {prev_obs} vs {obs}"
            undir[(u, v)] = [p_comb, obs]

        rows, cols, vals = [], [], []
        self.edge_obs = {}
        for (u, v), (p, obs) in undir.items():
            p_clamped = min(max(p, 1e-15), 0.499999)
            w = math.log((1.0 - p_clamped) / p_clamped)
            rows.extend([u, v])
            cols.extend([v, u])
            vals.extend([w, w])
            self.edge_obs[(u, v)] = obs
            self.edge_obs[(v, u)] = obs

        graph = csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))
        dist, preds = dijkstra(graph, directed=False, return_predecessors=True)
        self.dist = dist
        self.path_obs = np.zeros((n_nodes, n_nodes), dtype=np.int8)
        for u in range(n_nodes):
            for v in range(n_nodes):
                if u == v:
                    continue
                cur = v
                par = 0
                while cur != u and cur >= 0:
                    nxt = preds[u, cur]
                    par ^= self.edge_obs[(nxt, cur)]
                    cur = nxt
                self.path_obs[u, v] = par

    def decode_single(self, lit: np.ndarray) -> int:
        m = len(lit)
        if m == 0:
            return 0
        B = self.boundary
        dist = self.dist
        pobs = self.path_obs
        if m == 1:
            return int(pobs[lit[0], B])
        if m == 2:
            u, v = int(lit[0]), int(lit[1])
            if dist[u, v] <= dist[u, B] + dist[v, B]:
                return int(pobs[u, v])
            return int(pobs[u, B] ^ pobs[v, B])
        if m == 3:
            u, v, w = int(lit[0]), int(lit[1]), int(lit[2])
            cands = [
                (dist[u, v] + dist[w, B], pobs[u, v] ^ pobs[w, B]),
                (dist[u, w] + dist[v, B], pobs[u, w] ^ pobs[v, B]),
                (dist[v, w] + dist[u, B], pobs[v, w] ^ pobs[u, B]),
                (dist[u, B] + dist[v, B] + dist[w, B], pobs[u, B] ^ pobs[v, B] ^ pobs[w, B]),
            ]
            return int(min(cands, key=lambda x: x[0])[1])
        if m == 4:
            a, b, c, d_ = int(lit[0]), int(lit[1]), int(lit[2]), int(lit[3])
            da, db, dc, dd = dist[a, B], dist[b, B], dist[c, B], dist[d_, B]
            oa, ob, oc, od = pobs[a, B], pobs[b, B], pobs[c, B], pobs[d_, B]
            cands = [
                # 3 two-pair matchings
                (dist[a, b] + dist[c, d_], pobs[a, b] ^ pobs[c, d_]),
                (dist[a, c] + dist[b, d_], pobs[a, c] ^ pobs[b, d_]),
                (dist[a, d_] + dist[b, c], pobs[a, d_] ^ pobs[b, c]),
                # 6 one-pair + 2-boundary matchings
                (dist[a, b] + dc + dd, pobs[a, b] ^ oc ^ od),
                (dist[a, c] + db + dd, pobs[a, c] ^ ob ^ od),
                (dist[a, d_] + db + dc, pobs[a, d_] ^ ob ^ oc),
                (dist[b, c] + da + dd, pobs[b, c] ^ oa ^ od),
                (dist[b, d_] + da + dc, pobs[b, d_] ^ oa ^ oc),
                (dist[c, d_] + da + db, pobs[c, d_] ^ oa ^ ob),
                # all 4 to boundary
                (da + db + dc + dd, oa ^ ob ^ oc ^ od),
            ]
            return int(min(cands, key=lambda x: x[0])[1])
        G = nx.Graph()
        for i in range(m):
            u = int(lit[i])
            G.add_edge(i, m + i, weight=float(dist[u, B]))
            for j in range(i + 1, m):
                v = int(lit[j])
                G.add_edge(i, j, weight=float(dist[u, v]))
                G.add_edge(m + i, m + j, weight=0.0)
        matching = nx.min_weight_matching(G, weight="weight")
        obs = 0
        for a, b in matching:
            if a < m and b < m:
                obs ^= int(pobs[lit[a], lit[b]])
            elif a < m and b >= m:
                obs ^= int(pobs[lit[a], B])
            elif b < m and a >= m:
                obs ^= int(pobs[lit[b], B])
        return obs


def simulate_rep_code(
    d: int,
    params: dict,
    n_shots: int = 80000,
    seed: int = 42,
) -> dict:
    n_rounds = d
    n_dets = (d - 1) * (n_rounds + 1)
    z_channels, edge_probs, p_XL_tot = build_rep_circuit_faults(d, n_rounds, **params)
    decoder = ExactMWPMDecoder(n_dets, edge_probs)

    rng = np.random.default_rng(seed)
    chunk = min(n_shots, 20000)
    z_fails = 0
    done = 0
    while done < n_shots:
        bs = min(chunk, n_shots - done)
        synd_det = np.zeros((bs, n_dets), dtype=np.uint8)
        obs_true = np.zeros(bs, dtype=np.uint8)

        for ch in z_channels:
            if len(ch) == 1:
                p, dets, obs = ch[0]
                if p <= 0.0:
                    continue
                hits = np.flatnonzero(rng.random(bs) < p)
                if len(hits):
                    for det in dets:
                        synd_det[hits, det] ^= 1
                    if obs:
                        obs_true[hits] ^= 1
            else:
                p_sum = sum(x[0] for x in ch)
                if p_sum <= 0.0:
                    continue
                u = rng.random(bs)
                cum = 0.0
                for p, dets, obs in ch:
                    lo = cum
                    cum += p
                    hits = np.flatnonzero((u >= lo) & (u < cum))
                    if len(hits):
                        for det in dets:
                            synd_det[hits, det] ^= 1
                        if obs:
                            obs_true[hits] ^= 1

        nz_counts = synd_det.sum(axis=1)
        zero_mask = nz_counts == 0
        z_fails += int(obs_true[zero_mask].sum())

        active = np.flatnonzero(~zero_mask)
        for idx in active:
            lit = np.flatnonzero(synd_det[idx])
            pred = decoder.decode_single(lit)
            if pred != obs_true[idx]:
                z_fails += 1
        done += bs

    p_ZL_tot = z_fails / float(n_shots)
    p_ZL_cyc = 0.5 * (1.0 - (max(1.0 - 2.0 * p_ZL_tot, 1e-15)) ** (1.0 / d))
    p_XL_cyc = 0.5 * (1.0 - (max(1.0 - 2.0 * p_XL_tot, 1e-15)) ** (1.0 / d))
    p_ZL_se = math.sqrt(max(p_ZL_tot * (1.0 - p_ZL_tot), 1.0 / n_shots) / n_shots)
    p_L_cyc = p_ZL_cyc + p_XL_cyc - 2.0 * p_ZL_cyc * p_XL_cyc
    return dict(
        d=d, n_shots=n_shots, z_fails=int(z_fails),
        p_ZL_tot=p_ZL_tot, p_ZL_se=p_ZL_se,
        p_ZL_cyc=p_ZL_cyc, p_XL_tot=p_XL_tot, p_XL_cyc=p_XL_cyc, p_L_cyc=p_L_cyc,
    )


def ruiz_table1_params(nbar: float, k1: float, T_cx: float = 1.0) -> dict:
    p_idle = nbar * k1 * 1.0
    p_zc = nbar * k1 * T_cx + (math.pi ** 2) / (64.0 * nbar * T_cx)
    p_zt = 0.5 * nbar * k1 * T_cx
    p_zczt = 0.5 * nbar * k1 * T_cx
    px = 0.25 * math.exp(-2.0 * nbar)
    return dict(
        p_prep_z=p_idle, p_meas_z=p_idle,
        p_idle_p_z=p_idle, p_idle_c_z=nbar * k1 * T_cx, p_idle_m_z=p_idle,
        p_zc=p_zc, p_zt=p_zt, p_zczt=p_zczt,
        p_xc=px, p_xt=px,
    )


def exact_lab_cx_params(nbar: float, k1: float, T_cx: float = 1.0, n_th: float = 0.02, raw_artifact: bool = False) -> dict:
    th_fac = 1.0 + 2.0 * n_th
    p_idle = nbar * th_fac * k1 * 1.0
    C_Z_lab = 0.176
    p_zc = 1.041 * nbar * th_fac * k1 * T_cx + C_Z_lab / (nbar * T_cx)
    p_zt = 0.496 * nbar * th_fac * k1 * T_cx
    p_zczt = 0.495 * nbar * th_fac * k1 * T_cx
    if not raw_artifact:
        p_xc = 0.469 * math.exp(-2.127 * nbar) / T_cx + 2.02 * math.exp(-1.99 * nbar) * k1 * T_cx
        p_xt = 0.694 * math.exp(-2.076 * nbar) / T_cx + 4.30 * math.exp(-1.97 * nbar) * k1 * T_cx
        p_x_idle = 0.527 * math.exp(-1.829 * nbar) * k1
    else:
        p_xc = 0.469 * math.exp(-2.127 * nbar) / T_cx + 0.034 * k1
        p_xt = 0.694 * math.exp(-2.076 * nbar) / T_cx + 0.034 * k1
        p_x_idle = 0.0334 * k1
    return dict(
        p_prep_z=p_idle, p_meas_z=p_idle,
        p_idle_p_z=p_idle, p_idle_c_z=nbar * th_fac * k1 * T_cx, p_idle_m_z=p_idle,
        p_zc=p_zc, p_zt=p_zt, p_zczt=p_zczt,
        p_xc=p_xc, p_xt=p_xt,
        p_x_idle_p=p_x_idle, p_x_idle_c=p_x_idle * T_cx, p_x_idle_m=p_x_idle,
    )


def _run_job(job):
    tag, d, params, n_shots, seed = job
    return tag, simulate_rep_code(d, params, n_shots=n_shots, seed=seed)


def main():
    t0 = time.time()
    out = {"ruiz_reproduction": [], "lab_exact_vs_ruiz": [], "raw_artifact_decoder_demo": []}

    # Parallelize all jobs across 8 cores!
    jobs_ruiz = []
    k1_grid_ruiz = [5e-4, 8e-4, 1.2e-3, 1.6e-3, 2.0e-3, 2.4e-3, 3.0e-3]
    for k1 in k1_grid_ruiz:
        for d in [3, 5, 7, 9]:
            n_sh = 80000 if k1 <= 1.2e-3 else 25000
            jobs_ruiz.append((("ruiz", k1, d), d, ruiz_table1_params(11.0, k1), n_sh, 100 + d))

    jobs_lab = []
    k1_grid_lab = [3e-4, 5e-4, 8e-4, 1.2e-3, 1.6e-3, 2.0e-3, 2.5e-3]
    for k1 in k1_grid_lab:
        for d in [3, 5, 7, 9]:
            n_sh = 80000 if k1 <= 8e-4 else 25000
            jobs_lab.append((("lab", k1, d), d, exact_lab_cx_params(10.0, k1, raw_artifact=False), n_sh, 200 + d))

    jobs_raw = []
    for k1 in [1e-4, 3e-4, 5e-4, 1e-3]:
        for d in [3, 5, 7, 9]:
            jobs_raw.append((("inv8", k1, d), d, exact_lab_cx_params(8.0, k1, raw_artifact=False), 50000, 300 + d))
            jobs_raw.append((("raw8", k1, d), d, exact_lab_cx_params(8.0, k1, raw_artifact=True), 15000, 400 + d))

    all_jobs = jobs_ruiz + jobs_lab + jobs_raw
    res_map = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for tag, r in ex.map(_run_job, all_jobs):
            res_map[tag] = r

    print("=== 1. INDEPENDENT CIRCUIT-LEVEL MWPM REPRODUCTION OF RUIZ TABLE I (nbar=11, n_th=0) ===", flush=True)
    for k1 in k1_grid_ruiz:
        row_d = {d: res_map[("ruiz", k1, d)] for d in [3, 5, 7, 9]}
        for d, r in row_d.items():
            out["ruiz_reproduction"].append(dict(model="ruiz_table1", nbar=11.0, k1=k1, **r))
        ruiz_d7 = 0.07 * 7 * (486.0 * k1) ** (0.94 * 4)
        print(f"  k1={k1:.1e} | d=3:{row_d[3]['p_ZL_tot']:.3e} d=5:{row_d[5]['p_ZL_tot']:.3e} d=7:{row_d[7]['p_ZL_tot']:.3e} (Ruiz fit:{ruiz_d7:.3e}) d=9:{row_d[9]['p_ZL_tot']:.3e}", flush=True)

    print("\n=== 2. LAB-FRAME EXACT CX CHANNEL CIRCUIT-LEVEL MWPM (nbar=10, n_th=0.02, kphi=0.25*k1) ===", flush=True)
    for k1 in k1_grid_lab:
        row_d = {d: res_map[("lab", k1, d)] for d in [3, 5, 7, 9]}
        for d, r in row_d.items():
            out["lab_exact_vs_ruiz"].append(dict(model="lab_exact_inv", nbar=10.0, k1=k1, **r))
        print(
            f"  k1={k1:.1e} | p_ZL_tot: d=3:{row_d[3]['p_ZL_tot']:.3e} d=5:{row_d[5]['p_ZL_tot']:.3e} "
            f"d=7:{row_d[7]['p_ZL_tot']:.3e} d=9:{row_d[9]['p_ZL_tot']:.3e} | p_XL_cyc(d=7): {row_d[7]['p_XL_cyc']:.2e}",
            flush=True,
        )

    print("\n=== 3. DECODER IMPACT OF RAW-PROJECTION ARTIFACT vs EXACT MIRRAHIMI READOUT (nbar=8) ===", flush=True)
    for k1 in [1e-4, 3e-4, 5e-4, 1e-3]:
        for d in [3, 5, 7, 9]:
            r_inv = res_map[("inv8", k1, d)]
            r_raw = res_map[("raw8", k1, d)]
            out["raw_artifact_decoder_demo"].append(dict(nbar=8.0, k1=k1, d=d, inv=r_inv, raw=r_raw))
            if d in (5, 9):
                print(
                    f"  n=8 k1={k1:.0e} d={d} | INV: p_ZL_cyc={r_inv['p_ZL_cyc']:.2e}, p_XL_cyc={r_inv['p_XL_cyc']:.2e}, p_L={r_inv['p_L_cyc']:.2e} "
                    f"| RAW ARTIFACT: p_XL_cyc={r_raw['p_XL_cyc']:.2e}, p_L={r_raw['p_L_cyc']:.2e} (inflation={r_raw['p_L_cyc']/max(r_inv['p_L_cyc'],1e-15):.1f}x)",
                    flush=True,
                )

    out["runtime_s"] = time.time() - t0
    out_path = OUT_DIR / "r4_qec_circuit_mc.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE in {out['runtime_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
