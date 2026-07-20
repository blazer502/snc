"""Rung A exploratory scaling check (NOT the pre-registered gate): does the morph-point gap G
grow with the number of pairs P, as the subunit-routing hypothesis predicts? K=P (one subunit
per pair), matched TOTAL params, 5 seeds, paired within-seed G. See docs/rung-a-results.md.

Result: G is negative-to-zero across P in {2,4,6,8} -> no morphological advantage -> Rung A NO-GO.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rung_a import make_binding_task, TimingNet, train_eval, match_H, to_dev, CFG  # noqa: E402
import torch  # noqa: E402


def main():
    CFG['epochs'], CFG['bs'] = 60, 256
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("EXPLORATORY P-sweep: morph(K=P, Hm=8) vs matched-param point, 5 seeds, 60 epochs")
    print(f"{'P':>2} {'ncls':>4} {'morph':>14} {'point':>14} {'G(paired)':>16} {'params':>7}")
    for P in [2, 4, 6, 8]:
        C, ncls, K = 2 * P, P + 1, P
        Xtr, ytr = make_binding_task(3000, P, 40, 2, seed=0)
        Xte, yte = make_binding_task(1200, P, 40, 2, seed=999)
        Xtr, ytr = to_dev(Xtr, ytr, dev); Xte, yte = to_dev(Xte, yte, dev)
        npar = TimingNet(C, 8, ncls, arch='morph', K=K, d_max=13).n_params()
        Hp = match_H('point', npar, C, ncls, K, 13)
        mo = np.array([train_eval(TimingNet(C, 8, ncls, arch='morph', K=K, d_max=13, seed=s), Xtr, ytr, Xte, yte, dev) for s in range(5)])
        po = np.array([train_eval(TimingNet(C, Hp, ncls, arch='point', K=K, d_max=13, seed=s), Xtr, ytr, Xte, yte, dev) for s in range(5)])
        G = mo - po
        tstat = G.mean() / (G.std(ddof=1) / np.sqrt(5) + 1e-9)
        print(f"{P:>2} {ncls:>4} {mo.mean():.3f}+/-{mo.std():.3f} {po.mean():.3f}+/-{po.std():.3f}  "
              f"{G.mean():+.3f}+/-{G.std(ddof=1):.3f} t={tstat:+.2f}  ~{npar}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
