#!/usr/bin/env python3
"""Modelo analitico da FFT hibrida (transposicao 2D, MPI+OpenMP).

Ver formulacao completa em docs/modelo_analitico.pdf / .tex.

Equacoes implementadas:

  T_fft  = tc  * n / (p * t) * log2(n)          # FFTs locais
  T_tw   = t_tw * n / (p * t)                   # fatores de twiddle
  T_cp   = 2 * q * t_cp * n / (p * eta(t))      # pack/unpack (eta = min(t, t_sat))
  T_comm = q * [ (r-1)*(ts_in  + tw_in  * n/p^2)
               + (p-r)*(ts_net + r*tw_net * n/p^2) ]
  T_P    = T_fft + T_tw + T_cp + T_comm

  q = 2 (ordem natural) ou 1 (-N)
  r = ranks por no = min(p, cores_per_node // t)
  eta(t) limita o ganho de threads na componente de copia (banda de memoria)

Parametros do JSON (--params):
  tc, t_tw, t_cp          custos de computacao / twiddle / copia  [s]
  ts_in, tw_in            latencia e tempo/palavra intra-no       [s]
  ts_net, tw_net          latencia e tempo/palavra inter-no       [s]
  cores_per_node          nucleos por no
  t_sat                   limite de threads efetivas na copia
  label                   rotulo descritivo (graficos)

Uso:
  python3 scripts/model.py --params docs/params_ilustrativo.json --logn 26 --out results/model
  python3 scripts/model.py --params docs/params_ilustrativo.json --logn 26 \
      --compare results/strong.csv --out results/model

O erro relativo medio impresso com --compare usa t_avg do CSV como referencia.
Parametros ilustrativos NAO equivalem a calibracao experimental.
"""
import argparse, csv, json, math, os
from types import SimpleNamespace
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def layout(p, t, m):
    r = max(1, min(p, m.cores_per_node // t))
    return r, p / r

def parts(n, p, t, m, q=2):
    """Componentes do tempo (s). None se inviavel (p > sqrt(n) ou t > cores/no)."""
    if p * p > n or t > m.cores_per_node: return None
    L = math.log2(n); r, nu = layout(p, t, m); mm = n / p**2
    return dict(
        fft  = m.tc * n / (p * t) * L,
        tw   = m.t_tw * n / (p * t),
        cp   = 2 * q * m.t_cp * n / (p * min(t, m.t_sat)),
        comm = q * ((r - 1) * (m.ts_in + m.tw_in * mm) + (p - r) * (m.ts_net + r * m.tw_net * mm)))

def T(n, p, t, m, q=2):
    d = parts(n, p, t, m, q); return None if d is None else sum(d.values())

def T_binex(n, p, t, m):
    """Binary-exchange (Eq. 13.4 do livro) com hierarquia: log2(r) trocas intra-no, log2(nu) inter-no."""
    r, nu = layout(p, t, m); L = math.log2(n)
    return (m.tc * n / (p * t) * L + math.log2(r) * (m.ts_in + m.tw_in * n / p)
            + (math.log2(nu) if nu > 1 else 0) * (m.ts_net + r * m.tw_net * n / p))

def speedup_eff(n, p, t, m, q=2):
    tp, t1 = T(n, p, t, m, q), T(n, 1, 1, m, q)
    if tp is None: return None, None
    return t1 / tp, t1 / tp / (p * t)

def min_logn_for_eff(P, t, E, m, q=2):
    p = P // t
    for L in range(max(2, int(math.ceil(2 * math.log2(max(p, 1))))), 41):
        s = speedup_eff(2**L, p, t, m, q)
        if s[1] is not None and s[1] >= E: return L
    return float("nan")

def pow2(a, b): return [2**i for i in range(int(math.log2(a)), int(math.log2(b)) + 1)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="docs/params.json")
    ap.add_argument("--logn", type=int, default=26)
    ap.add_argument("--eff", type=float, default=0.5, help="eficiencia alvo p/ isoeficiencia")
    ap.add_argument("--maxcores", type=int, default=1024)
    ap.add_argument("--compare", help="CSV de escalabilidade forte medido (results/strong.csv)")
    ap.add_argument("--out", default="docs/fig")
    a = ap.parse_args()
    prm = a.params if os.path.exists(a.params) else "docs/params_ilustrativo.json"
    d = json.load(open(prm)); d.pop("_comentario", None)
    m = SimpleNamespace(**d); tag = m.label if hasattr(m, "label") else ""
    os.makedirs(a.out, exist_ok=True); n = 2**a.logn
    print(f"parametros: {prm} ({tag})")

    # 1) speedup e eficiencia previstos
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for t in [1, 2, 4, 8, 16, 32]:
        if t > m.cores_per_node: continue
        xs, ss, es = [], [], []
        for p in pow2(1, a.maxcores // t):
            s, e = speedup_eff(n, p, t, m)
            if s is None: continue
            xs.append(p * t); ss.append(s); es.append(e)
        lab = "t=1 (MPI puro)" if t == 1 else f"t={t}"
        ax[0].plot(xs, ss, "o-", ms=3, label=lab); ax[1].plot(xs, es, "o-", ms=3, label=lab)
    ax[0].plot([1, a.maxcores], [1, a.maxcores], "k--", lw=.8, label="ideal")
    for x in ax: x.set_xscale("log", base=2); x.grid(alpha=.3); x.legend(fontsize=7); x.set_xlabel("nucleos P = p x t")
    ax[0].set_yscale("log", base=2); ax[0].set_ylabel("speedup previsto"); ax[1].set_ylabel("eficiencia prevista")
    fig.suptitle(f"Modelo, n=2^{a.logn}  [parametros {tag}]", fontsize=9); fig.tight_layout()
    fig.savefig(f"{a.out}/model_speedup.png", dpi=150); plt.close(fig)

    # 2) isoeficiencia: menor n que mantem E >= alvo
    fig, ax = plt.subplots(figsize=(6, 4))
    for t in [1, 4, 16]:
        xs, ys = [], []
        for P in pow2(t, a.maxcores):
            L = min_logn_for_eff(P, t, a.eff, m)
            if not math.isnan(L): xs.append(P); ys.append(L)
        ax.plot(xs, ys, "o-", ms=3, label="t=1 (MPI puro)" if t == 1 else f"t={t}")
    ax.set_xscale("log", base=2); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set(xlabel="nucleos P", ylabel="log2(n) minimo", title=f"Isoeficiencia (E>={a.eff}) [{tag}]")
    fig.tight_layout(); fig.savefig(f"{a.out}/model_isoefficiency.png", dpi=150); plt.close(fig)

    # 3) decomposicao do tempo para P fixo
    P = min(256, a.maxcores); fig, ax = plt.subplots(figsize=(7, 4)); labs = []; bots = {}
    cfgs = [(P // t, t) for t in [1, 2, 4, 8, 16, 32] if t <= m.cores_per_node and parts(2**28, P // t, t, m)]
    for i, (p, t) in enumerate(cfgs):
        dd = parts(2**28, p, t, m); b = 0
        for k, c in zip(["fft", "tw", "cp", "comm"], ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
            ax.bar(i, dd[k], bottom=b, color=c, label=k if i == 0 else None); b += dd[k]
        labs.append(f"{p}x{t}")
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs); ax.legend(fontsize=8)
    ax.set(xlabel="p x t", ylabel="tempo previsto (s)", title=f"Componentes, P={P}, n=2^28 [{tag}]")
    fig.tight_layout(); fig.savefig(f"{a.out}/model_breakdown.png", dpi=150); plt.close(fig)

    # 4) transposicao 2D x binary-exchange
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for p, t, ls in [(64, 1, "-"), (16, 4, "--")]:
        Ls = [L for L in range(10, 31) if 2**L >= p * p]
        ax.plot(Ls, [T(2**L, p, t, m, 1) for L in Ls], ls, color="tab:blue", label=f"transposicao 2D (-N), p={p}, t={t}")
        ax.plot(Ls, [T_binex(2**L, p, t, m) for L in Ls], ls, color="tab:red", label=f"binary-exchange, p={p}, t={t}")
    ax.set_yscale("log"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    ax.set(xlabel="log2(n)", ylabel="tempo previsto (s)", title=f"Transposicao 2D x binary-exchange [{tag}]")
    fig.tight_layout(); fig.savefig(f"{a.out}/model_crossover.png", dpi=150); plt.close(fig)

    # 5) modelo x medido
    if a.compare and os.path.exists(a.compare):
        rows = [r for r in csv.DictReader(open(a.compare))]
        fig, ax = plt.subplots(figsize=(6.5, 4)); errs = []
        for t in sorted({int(r["threads"]) for r in rows}):
            rs = sorted([r for r in rows if int(r["threads"]) == t], key=lambda r: int(r["cores"]))
            xs = [int(r["cores"]) for r in rs]; ms = [float(r["t_avg"]) for r in rs]
            mo = [T(int(r["n"]), int(r["p"]), t, m, 2 if r["order"] == "natural" else 1) for r in rs]
            l, = ax.plot(xs, ms, "o-", label=f"medido t={t}")
            ax.plot(xs, mo, "x--", color=l.get_color(), label=f"modelo t={t}")
            errs += [abs(a_ - b_) / a_ for a_, b_ in zip(ms, mo) if b_]
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        ax.set(xlabel="nucleos", ylabel="tempo (s)", title="Modelo x medido")
        fig.tight_layout(); fig.savefig(f"{a.out}/model_vs_measured.png", dpi=150); plt.close(fig)
        if errs: print(f"erro relativo medio modelo x medido: {100*sum(errs)/len(errs):.1f}%")
    print("figuras em", a.out)

if __name__ == "__main__":
    main()
