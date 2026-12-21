"""Parallel update for Section 4 of r4_memory_buffer.json:
Proper pumped Kerr confinement H_K = -K (a^dag^2 - alpha^2)(a^2 - alpha^2)
plus both uncompensated chi_ab n_a n_b and compensated chi_ab (n_a - nbar) n_b
in the explicit 2-mode memory+buffer master equation (nbar=4, xi=0.15, T=4, noisy idle).
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
import r4_memory_buffer_audit as mb


def _worker(job):
    tag, kw = job
    return tag, mb.run_mb_case(**kw)


if __name__ == "__main__":
    t0 = time.time()
    jobs = [
        ("base_K0_chi0",    dict(nbar=4.0, xi=0.15, T=4.0, env="idle", K_kerr=0.0, chi_ab=0.0, comp_cross_kerr=False, Nm=22, Nb=5)),
        ("chi_uncomp_0.2",  dict(nbar=4.0, xi=0.15, T=4.0, env="idle", K_kerr=0.0, chi_ab=0.2, comp_cross_kerr=False, Nm=22, Nb=5)),
        ("chi_uncomp_0.5",  dict(nbar=4.0, xi=0.15, T=4.0, env="idle", K_kerr=0.0, chi_ab=0.5, comp_cross_kerr=False, Nm=22, Nb=5)),
        ("chi_uncomp_1.0",  dict(nbar=4.0, xi=0.15, T=4.0, env="idle", K_kerr=0.0, chi_ab=1.0, comp_cross_kerr=False, Nm=22, Nb=5)),
        ("chi_uncomp_2.0",  dict(nbar=4.0, xi=0.15, T=4.0, env="idle", K_kerr=0.0, chi_ab=2.0, comp_cross_kerr=False, Nm=22, Nb=5)),
        ("chi_comp_0.5",    dict(nbar=4.0, xi=0.15, T=4.0, env="idle", K_kerr=0.0, chi_ab=0.5, comp_cross_kerr=True,  Nm=22, Nb=5)),
        ("chi_comp_1.0",    dict(nbar=4.0, xi=0.15, T=4.0, env="idle", K_kerr=0.0, chi_ab=1.0, comp_cross_kerr=True,  Nm=22, Nb=5)),
        ("chi_comp_2.0",    dict(nbar=4.0, xi=0.15, T=4.0, env="idle", K_kerr=0.0, chi_ab=2.0, comp_cross_kerr=True,  Nm=22, Nb=5)),
        ("kerr_pumped_0.5", dict(nbar=4.0, xi=0.15, T=4.0, env="idle", K_kerr=0.5, chi_ab=0.0, comp_cross_kerr=False, Nm=22, Nb=5)),
        ("kerr_pumped_1.0", dict(nbar=4.0, xi=0.15, T=4.0, env="idle", K_kerr=1.0, chi_ab=0.0, comp_cross_kerr=False, Nm=22, Nb=5)),
        ("kerr_pumped_2.0", dict(nbar=4.0, xi=0.15, T=4.0, env="idle", K_kerr=2.0, chi_ab=0.0, comp_cross_kerr=False, Nm=22, Nb=5)),
        ("combo_K1_chi0.5", dict(nbar=4.0, xi=0.15, T=4.0, env="idle", K_kerr=1.0, chi_ab=0.5, comp_cross_kerr=True,  Nm=22, Nb=5)),
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for tag, r in ex.map(_worker, jobs):
            r["tag"] = tag
            rows.append(r)
            print(
                f"  {tag:16s} ({r['wall_s']:5.1f}s) | tr={r['tr_err_rel']:.1e} n_b={r['n_buf_end']:.2e} "
                f"| pX_raw={r['pX_raw']:.4e} pX_inv={r['pX_inv']:.4e} pZ_inv={r['pZ_inv']:.5f}",
                flush=True,
            )
    p = OUT_DIR / "r4_memory_buffer.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["cross_kerr_kerr"] = rows
    d["cross_kerr_update_wall_s"] = time.time() - t0
    p.write_text(json.dumps(d, indent=2), encoding="utf-8")
    print(f"Updated {p} in {time.time()-t0:.1f}s", flush=True)
