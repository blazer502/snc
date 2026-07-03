"""H2 probe (research-roadmap-v3 §3) -- structure as a generalization prior.

The one capability hypothesis never tested here: does a MODULAR prior out-generalize a
matched MONOLITH on OOD compositional tasks -- with BACKPROP ON BOTH SIDES, so the
weak-local-learning confound that poisoned every prior negative gate is removed?

Task: SCAN (command -> action seq2seq). Two splits:
  simple  -- i.i.d. random split (control: both models should do well)
  length  -- OOD: test actions are LONGER than any seen in training (compositional
             length generalization -- where vanilla seq2seq famously fails)

Two models at MATCHED params AND FLOPs, same optimizer (backprop):
  dense    -- standard Transformer encoder-decoder (monolith)
  modular  -- identical, but each FFN is a SOFT-ROUTED MIXTURE of K experts (each of
              width d_ff/K, all active, per-token learned gating): a mild modular/routing
              inductive bias at the SAME param and FLOP budget (+ a tiny router).

GO (roadmap): modular beats the matched monolith on the OOD (length) split by more than
seed noise, while TYING/LOSING i.i.d. (proving the win is generalization, not capacity).
NO-GO: no OOD win -> structure-as-capability is falsified on its best theoretical case.
Metric: exact-match sequence accuracy (greedy decode).
"""
import argparse
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "scan")
PAD, BOS, EOS = 0, 1, 2


# --------------------------------------------------------------------------------- data
def parse_scan(path):
    cmds, acts = [], []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        inp, out = line.split("OUT:")
        cmds.append(inp.replace("IN:", "").split())
        acts.append(out.split())
    return cmds, acts


def build_vocab(seqs, reserved=3):
    toks = sorted({t for s in seqs for t in s})
    stoi = {t: i + reserved for i, t in enumerate(toks)}
    return stoi


def encode(seq, stoi, add_bos_eos=False):
    ids = [stoi[t] for t in seq]
    if add_bos_eos:
        ids = [BOS] + ids + [EOS]
    return ids


COGS = os.path.join(os.path.dirname(DATA), "cogs")


def parse_cogs(path):
    src, tgt = [], []
    for line in open(path):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 2:
            continue
        src.append(parts[0].split())
        tgt.append(parts[1].split())
    return src, tgt


class Task:
    """A generalization task: one train set + one or more named eval sets (e.g. an i.i.d.
    and an OOD split) over a shared vocab. Uniform across SCAN and COGS."""
    def __init__(self, name, train_pairs, evals, n_in, n_out, device):
        self.name, self.train, self.evals = name, train_pairs, evals   # evals: {name: pairs}
        self.n_in, self.n_out, self.device = n_in, n_out, device

    def batches(self, data, bs, shuffle, g=None):
        idx = torch.randperm(len(data), generator=g).tolist() if shuffle else range(len(data))
        for s in range(0, len(data), bs):
            chunk = [data[i] for i in idx[s:s + bs]]
            src = nn.utils.rnn.pad_sequence([torch.tensor(c) for c, _ in chunk],
                                            batch_first=True, padding_value=PAD).to(self.device)
            tgt = nn.utils.rnn.pad_sequence([torch.tensor(t) for _, t in chunk],
                                            batch_first=True, padding_value=PAD).to(self.device)
            yield src, tgt


def _pack(cmds, acts, in_vocab, out_vocab):
    return list(zip([encode(c, in_vocab) for c in cmds],
                    [encode(a, out_vocab, add_bos_eos=True) for a in acts]))


def load_scan_task(split, device):
    tr_c, tr_a = parse_scan(os.path.join(DATA, f"{split}_train.txt"))
    te_c, te_a = parse_scan(os.path.join(DATA, f"{split}_test.txt"))
    iv, ov = build_vocab(tr_c + te_c), build_vocab(tr_a + te_a)
    return Task(split, _pack(tr_c, tr_a, iv, ov),
                {split: _pack(te_c, te_a, iv, ov)}, len(iv) + 3, len(ov) + 3, device)


def load_cogs_task(device, gen_stride=7):
    tr_c, tr_a = parse_cogs(os.path.join(COGS, "train.tsv"))
    te_c, te_a = parse_cogs(os.path.join(COGS, "test.tsv"))     # i.i.d.
    ge_c, ge_a = parse_cogs(os.path.join(COGS, "gen.tsv"))      # OOD systematic generalization
    iv = build_vocab(tr_c + te_c + ge_c)
    ov = build_vocab(tr_a + te_a + ge_a)
    # gen.tsv is shuffled across its 21 categories; a fixed stride subsamples all of them
    # evenly (~1000/stride each -- verified 21/21 present) for tractable autoregressive eval.
    ge_c, ge_a = ge_c[::gen_stride], ge_a[::gen_stride]
    evals = {"iid": _pack(te_c, te_a, iv, ov), "gen": _pack(ge_c, ge_a, iv, ov)}
    return Task("cogs", _pack(tr_c, tr_a, iv, ov), evals, len(iv) + 3, len(ov) + 3, device)


# ------------------------------------------------------------------------------- models
class DenseFFN(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d_ff), nn.ReLU(), nn.Linear(d_ff, d))

    def forward(self, x):
        return self.net(x)


class ModularFFN(nn.Module):
    """Soft-routed mixture of K experts, each of width d_ff/K, ALL active, per-token gating.
    Params = K*(2*d*(d_ff/K)) + d*K = 2*d*d_ff + d*K ~= DenseFFN params (+ tiny router).
    FLOPs likewise matched (all experts active, each 1/K the width) + router."""
    def __init__(self, d, d_ff, k=4):
        super().__init__()
        assert d_ff % k == 0
        e = d_ff // k
        self.k, self.e = k, e
        self.w1 = nn.Parameter(torch.empty(k, d, e))
        self.w2 = nn.Parameter(torch.empty(k, e, d))
        self.b1 = nn.Parameter(torch.zeros(k, e))
        self.b2 = nn.Parameter(torch.zeros(d))
        self.router = nn.Linear(d, k)
        # init each expert with its TRUE per-expert fan-in (the 3-D einsum tensors fool
        # kaiming's fan-in inference, which would shrink the branch ~11x and handicap modular).
        # bound = 1/sqrt(fan_in) matches nn.Linear's default kaiming_uniform(a=sqrt(5)).
        nn.init.uniform_(self.w1, -1.0 / math.sqrt(d), 1.0 / math.sqrt(d))   # w1 maps d -> e
        nn.init.uniform_(self.w2, -1.0 / math.sqrt(e), 1.0 / math.sqrt(e))   # w2 maps e -> d

    def forward(self, x):                              # x: [B,T,d]
        gate = torch.softmax(self.router(x), dim=-1)   # [B,T,k]
        h = torch.einsum("btd,kde->btke", x, self.w1) + self.b1        # [B,T,k,e]
        h = torch.relu(h)
        o = torch.einsum("btke,ked->btkd", h, self.w2)                 # [B,T,k,d]
        return (gate.unsqueeze(-1) * o).sum(2) + self.b2               # [B,T,d]


def make_ffn(kind, d, d_ff, k):
    return ModularFFN(d, d_ff, k) if kind == "modular" else DenseFFN(d, d_ff)


class Layer(nn.Module):
    def __init__(self, d, nhead, d_ff, ffn_kind, k, cross=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, nhead, batch_first=True)
        self.cross = cross
        if cross:
            self.cross_attn = nn.MultiheadAttention(d, nhead, batch_first=True)
            self.n_cross = nn.LayerNorm(d)
        self.ffn = make_ffn(ffn_kind, d, d_ff, k)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x, mem=None, attn_mask=None, kpm=None, mem_kpm=None):
        h, _ = self.self_attn(x, x, x, attn_mask=attn_mask, key_padding_mask=kpm)
        x = self.n1(x + h)
        if self.cross:
            h, _ = self.cross_attn(x, mem, mem, key_padding_mask=mem_kpm)
            x = self.n_cross(x + h)
        x = self.n2(x + self.ffn(x))
        return x


class Seq2Seq(nn.Module):
    def __init__(self, n_in, n_out, ffn_kind, d=128, nhead=4, d_ff=512, nlayers=2, k=4, maxlen=600):
        super().__init__()
        self.src_emb = nn.Embedding(n_in, d, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(n_out, d, padding_idx=PAD)
        self.pos = nn.Parameter(0.02 * torch.randn(1, maxlen, d))
        self.enc = nn.ModuleList([Layer(d, nhead, d_ff, ffn_kind, k) for _ in range(nlayers)])
        self.dec = nn.ModuleList([Layer(d, nhead, d_ff, ffn_kind, k, cross=True) for _ in range(nlayers)])
        self.out = nn.Linear(d, n_out)
        self.d = d

    def encode(self, src):
        x = self.src_emb(src) + self.pos[:, :src.size(1)]
        kpm = src == PAD
        for l in self.enc:
            x = l(x, kpm=kpm)
        return x, kpm

    def decode(self, tgt, mem, mem_kpm):
        T = tgt.size(1)
        x = self.tgt_emb(tgt) + self.pos[:, :T]
        causal = torch.triu(torch.full((T, T), float("-inf"), device=tgt.device), 1)
        tkpm = tgt == PAD
        for l in self.dec:
            x = l(x, mem=mem, attn_mask=causal, kpm=tkpm, mem_kpm=mem_kpm)
        return self.out(x)

    def forward(self, src, tgt_in):
        mem, mem_kpm = self.encode(src)
        return self.decode(tgt_in, mem, mem_kpm)


# --------------------------------------------------------------------------- train/eval
@torch.no_grad()
def exact_match(model, data, ds, maxlen=160):        # covers COGS train-length outputs (<=153); longer recursion cases legitimately fail
    model.eval()
    correct = 0
    for src, tgt in ds.batches(data, 256, shuffle=False):
        mem, mem_kpm = model.encode(src)
        B = src.size(0)
        ys = torch.full((B, 1), BOS, device=src.device)
        done = torch.zeros(B, dtype=torch.bool, device=src.device)
        for _ in range(maxlen):
            logits = model.decode(ys, mem, mem_kpm)[:, -1]
            nxt = logits.argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], 1)
            done |= nxt.squeeze(1) == EOS
            if done.all():
                break
        for b in range(B):
            pred = ys[b, 1:].tolist()
            pred = pred[:pred.index(EOS)] if EOS in pred else pred
            gold = tgt[b, 1:].tolist()
            gold = gold[:gold.index(EOS)] if EOS in gold else [t for t in gold if t != PAD]
            correct += int(pred == gold)
    return correct / len(data)


def run(kind, task, epochs, seed, device, d, d_ff, nlayers, k, lr=3e-4, bs=256):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1)
    model = Seq2Seq(task.n_in, task.n_out, kind, d=d, d_ff=d_ff, nlayers=nlayers, k=k).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        model.train()
        for src, tgt in task.batches(task.train, bs, shuffle=True, g=g):
            opt.zero_grad()
            logits = model(src, tgt[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, task.n_out), tgt[:, 1:].reshape(-1),
                                   ignore_index=PAD)
            loss.backward()
            opt.step()
    accs = {name: exact_match(model, data, task) for name, data in task.evals.items()}
    return accs, sum(p.numel() for p in model.parameters())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="scan", choices=["scan", "cogs"])
    ap.add_argument("--splits", default="simple,length", help="SCAN splits (ignored for cogs)")
    ap.add_argument("--kinds", default="dense,modular")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--d-ff", type=int, default=512)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--k", type=int, default=4, help="experts in the modular FFN")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    kinds = a.kinds.split(",")
    if a.dataset == "cogs":
        tasks = [load_cogs_task(a.device)]
    else:
        tasks = [load_scan_task(s, a.device) for s in a.splits.split(",")]

    t0 = time.time()
    res = {}                                             # (eval_name, kind) -> (mean,std,params)
    params = {}
    for task in tasks:
        for kind in kinds:
            per_eval = {name: [] for name in task.evals}
            p = 0
            for s in range(a.seeds):
                accs, p = run(kind, task, a.epochs, s, a.device, a.d, a.d_ff, a.layers, a.k)
                for name, v in accs.items():
                    per_eval[name].append(v)
            params[kind] = p
            for name, vals in per_eval.items():
                res[(name, kind)] = (float(np.mean(vals)), float(np.std(vals)), p)
                print(f"  {task.name}/{name:8} {kind:8}: {np.mean(vals):.3f} +/- {np.std(vals):.3f} "
                      f"(params {p:,}; {time.time()-t0:.0f}s)")

    evals = [name for (name, _) in res]
    seen = list(dict.fromkeys(evals))
    print(f"\nH2 -- {a.dataset} structure-as-generalization ({a.seeds} seeds); exact-match seq acc\n")
    print(f"  {'eval split':<12}{'dense':>16}{'modular':>16}{'modular-dense':>16}")
    for name in seen:
        dm, ds_, _ = res.get((name, "dense"), (float('nan'),) * 3)
        mm, ms_, _ = res.get((name, "modular"), (float('nan'),) * 3)
        print(f"  {name:<12}{dm:>8.3f}+/-{ds_:<5.3f}{mm:>8.3f}+/-{ms_:<5.3f}{mm-dm:>+15.3f}")
    print("\n  GO: modular beats dense on the OOD split (> seed noise) while tying/losing i.i.d.")
    print(f"  param match: dense={params.get('dense',0):,} modular={params.get('modular',0):,} "
          f"(ratio {params.get('modular',1)/max(params.get('dense',1),1):.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
