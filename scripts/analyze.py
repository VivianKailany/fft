#!/usr/bin/env python3
"""Analise de escalabilidade: le results/*.csv e gera graficos + tabelas.

Uso:
  python3 scripts/analyze.py
  python3 scripts/analyze.py --ts 1.5e-6 --tw 6.5e-9

Entradas (geradas por scripts/bench.sh):
  results/strong.csv   escalabilidade forte  (n fixo, varia p e t)
  results/weak.csv     escalabilidade fraca  (n/nucleo constante)
  results/hybrid.csv   divisao p x t com mesmo numero de nucleos

Saidas:
  results/strong_scaling.png
  results/weak_scaling.png
  results/hybrid_breakdown.png
  (opcional) results/model_vs_measured.png  se --ts/--tw forem passados

Speedup e eficiencia (escalabilidade forte)
  Calculados sobre a coluna "compute", definida como a soma das fases:
    fft1 + twiddle + pack1 + fft2 + pack2
  O tempo total (t_avg) inclui tambem unpack e alltoall; o unpack com 1 thread
  distorce a base de comparacao, por isso a analise usa apenas a computacao.
  Base T1 = compute da configuracao p=1, t=1.

Indicador de eficiencia fraca (weak_eff)
  weak_eff = t_avg_ref * (log2(n) / log2(n_ref)) / t_avg
  Normaliza pelo crescimento do trabalho n log n quando n/nucleo e constante.
  Valores > 1 NAO sao eficiencia classica; indicam apenas que o tempo medido
  ficou abaixo do que a formula de referencia prevê.

Modelo simplificado do livro (Eq. 13.11, opcional via --ts/--tw):
  T_P = tc * (n/(p*t)) * log2(n) + q * (ts*(p-1) + tw * n/p)
  tc estimado da execucao serial: tc = T1 / (n log2 n)
  q = 2 (ordem natural) ou 1 (-N)
"""
import argparse, os, math
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PHASES = ["fft1", "twiddle", "pack1", "alltoall1", "unpack1", "fft2", "pack2", "alltoall2", "unpack2"]
OUT = "results"

def load(name):
    f = os.path.join(OUT, name)
    return pd.read_csv(f) if os.path.exists(f) and os.path.getsize(f) > 0 else None

def baseline(df):
    """T1 = tempo com p=1,t=1 para cada n (referencia de speedup)."""
    b = df[(df.p == 1) & (df.threads == 1)].groupby("n").t_avg.min()
    return b

def model_time(row, tc, ts, tw):
    n, p, t = row.n, row.p, row.threads
    q = 2 if row.order == "natural" else 1
    return tc * (n / (p * t)) * math.log2(n) + q * (ts * (p - 1) + tw * n / p)

COMPUTE = ["fft1", "twiddle", "pack1", "fft2", "pack2"]   # fases de computacao (sem unpack/alltoall)

def strong(df, ts, tw):
    """Speedup e eficiencia sobre a COMPUTACAO (FFTs+twiddle+pack).
    O tempo total com 1 processo/1 thread inclui o passo unpack (transposicao local),
    que tem comportamento atipico com 1 thread e distorce o speedup; por isso
    usamos a parte de computacao como base. O tempo total continua na tabela."""
    n = df.n.iloc[0]
    df = df.copy()
    df["compute"] = df[[c for c in COMPUTE if c in df]].sum(axis=1) if all(c in df for c in COMPUTE) else df.t_avg
    base_row = df[(df.p == 1) & (df.threads == 1)]
    if base_row.empty:
        print("[strong] sem execucao p=1,t=1 -> speedup relativo ao menor numero de nucleos")
        T1 = df.sort_values("cores").compute.iloc[0]
    else:
        T1 = float(base_row.compute.iloc[0])
    df["speedup"] = T1 / df.compute
    df["eff"] = df.speedup / df.cores
    print("\n=== Escalabilidade forte (n=%d) ===" % n)
    print("base de speedup = computacao do 1x1: %.2f s" % T1)
    print(df[["p", "threads", "cores", "t_avg", "compute", "speedup", "eff", "gflops"]].sort_values(["cores", "p"]).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for t, g in df.groupby("threads"):
        g = g.sort_values("cores")
        ax[0].plot(g.cores, g.speedup, "o-", label=f"{t} thr/proc")
        ax[1].plot(g.cores, g.eff, "o-", label=f"{t} thr/proc")
    mx = df.cores.max()
    ax[0].plot([1, mx], [1, mx], "k--", label="ideal")
    ax[0].set_xscale("log", base=2); ax[0].set_yscale("log", base=2)
    ax[1].set_xscale("log", base=2); ax[1].axhline(1, color="k", ls="--")
    ax[0].set(xlabel="nucleos (p x t)", ylabel="speedup (computacao)", title=f"Speedup sobre a computacao (n=2^{int(math.log2(n))})")
    ax[1].set(xlabel="nucleos (p x t)", ylabel="eficiencia", title="Eficiencia (computacao)")
    for a in ax: a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/strong_scaling.png", dpi=150); plt.close(fig)

    # modelo x medido
    if ts is not None and tw is not None and n in b:
        tc = b[n] / (n * math.log2(n))
        df["t_model"] = df.apply(lambda r: model_time(r, tc, ts, tw), axis=1)
        print(f"\ntc estimado = {tc:.3e} s ; ts={ts:.3e} ; tw={tw:.3e}")
        print(df[["p", "threads", "t_avg", "t_model"]].sort_values(["p", "threads"]).to_string(index=False))
        fig, ax = plt.subplots(figsize=(6, 4))
        for t, g in df.groupby("threads"):
            g = g.sort_values("cores")
            l, = ax.plot(g.cores, g.t_avg, "o-", label=f"medido, {t} thr/proc")
            ax.plot(g.cores, g.t_model, "x--", color=l.get_color(), label=f"modelo, {t} thr/proc")
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set(xlabel="nucleos", ylabel="tempo (s)", title="Modelo (Eq. 13.11) x medido"); ax.legend(fontsize=7); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(f"{OUT}/model_vs_measured.png", dpi=150); plt.close(fig)

def weak(df):
    print("\n=== Escalabilidade fraca (n/nucleo constante) ===")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for label, g in (("MPI puro (t=1)", df[df.threads == 1]), ("OpenMP puro (p=1)", df[df.p == 1])):
        g = g.sort_values("cores")
        if g.empty: continue
        # com n/nucleo fixo, o trabalho por nucleo cresce com log n; tempo ideal = T1 * (logn / logn_1)
        g = g.assign(weak_eff=g.t_avg.iloc[0] * (g.logn / g.logn.iloc[0]) / g.t_avg)
        print(label); print(g[["n", "p", "threads", "cores", "t_avg", "weak_eff"]].to_string(index=False))
        ax[0].plot(g.cores, g.t_avg, "o-", label=label)
        ax[1].plot(g.cores, g.weak_eff, "o-", label=label)
    ax[0].set(xlabel="nucleos", ylabel="tempo (s)", title="Escalabilidade fraca (n/nucleo fixo)"); ax[0].set_xscale("log", base=2)
    ax[1].set(xlabel="nucleos", ylabel="eficiencia fraca", title="Eficiencia fraca (trabalho n log n normalizado)"); ax[1].set_xscale("log", base=2)
    for a in ax: a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/weak_scaling.png", dpi=150); plt.close(fig)

def hybrid(df):
    print("\n=== Hibrido: mesma quantidade de nucleos, p x t variavel ===")
    df = df.sort_values("p")
    print(df[["p", "threads", "t_avg", "gflops"]].to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"{p}x{t}" for p, t in zip(df.p, df.threads)]
    bottom = [0.0] * len(df)
    for ph in PHASES:
        if ph in df and df[ph].sum() > 0:
            ax.bar(labels, df[ph], bottom=bottom, label=ph); bottom = [b + v for b, v in zip(bottom, df[ph])]
    ax.set(xlabel="processos MPI x threads OpenMP", ylabel="tempo por fase (s)", title="Decomposicao do tempo (max entre ranks)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{OUT}/hybrid_breakdown.png", dpi=150); plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts", type=float); ap.add_argument("--tw", type=float)
    a = ap.parse_args()
    for name, fn in (("strong.csv", lambda d: strong(d, a.ts, a.tw)), ("weak.csv", weak), ("hybrid.csv", hybrid)):
        d = load(name)
        if d is not None: fn(d)
        else: print(f"({name} nao encontrado, pulando)")
    print(f"\nGraficos em {OUT}/*.png")
