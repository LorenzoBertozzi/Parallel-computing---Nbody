#!/usr/bin/env python3
"""Gera gráficos comparativos do benchmark sequencial e do Callgrind."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE / "dados"
OUT = HERE / "graficos"
OUT.mkdir(parents=True, exist_ok=True)

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Gerado: {name}.png/.svg")

def load_csv(name):
    path = DATA / name
    if not path.exists():
        warnings.warn(f"Arquivo ausente: {path}")
        return None
    return pd.read_csv(path)

def plot_scaling():
    df = load_csv("benchmark_resumo.csv")
    if df is None or df.empty:
        return
    df = df.sort_values("N")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.errorbar(df["N"], df["mean_seconds"], yerr=df["std_seconds"],
                fmt="o-", capsize=5, linewidth=1.8, label="Tempo médio sequencial ± desvio-padrão")
    # Referência O(N²), normalizada no primeiro ponto: curva teórica, não medição.
    ref = df["mean_seconds"].iloc[0] * (df["N"] / df["N"].iloc[0]) ** 2
    ax.plot(df["N"], ref, "--", label="Referência teórica O(N²)")
    ax.set(title="Escalabilidade da versão sequencial (100 passos)",
           xlabel="Número de partículas (N)", ylabel="Tempo médio (s)")
    ax.grid(True, alpha=.3)
    ax.legend()
    save(fig, "01_escalabilidade_sequencial")

def plot_boxplot():
    df = load_csv("tempos_execucao.csv")
    if df is None or df.empty or "time_seconds" not in df:
        print("Boxplot não gerado: ainda não há medições individuais.")
        return
    df["time_seconds"] = pd.to_numeric(df["time_seconds"], errors="coerce")
    seq = df[df["mode"] == "sequencial"].copy()
    if seq.empty:
        print("Boxplot não gerado: não há linhas mode=sequencial.")
        return
    seq["config"] = seq.apply(lambda r: f"N={int(r.n)}, S={int(r.steps)}", axis=1)
    groups = [g["time_seconds"].dropna().values for _, g in seq.groupby("config", sort=False)]
    labels = [name for name, _ in seq.groupby("config", sort=False)]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.boxplot(groups, labels=labels, showmeans=True)
    ax.set(title="Variabilidade dos tempos — versão sequencial",
           xlabel="Configuração", ylabel="Tempo de parede (s)")
    ax.grid(True, axis="y", alpha=.3)
    save(fig, "02_boxplot_tempos")

def plot_runtime_comparison():
    df = load_csv("tempos_execucao.csv")
    if df is None or df.empty:
        print("Comparação de tempos não gerada: arquivo sem medições.")
        return
    df["time_seconds"] = pd.to_numeric(df["time_seconds"], errors="coerce")
    summary = (df.groupby(["mode", "n", "steps"])["time_seconds"]
                 .agg(["mean", "std"]).reset_index())
    seq = summary[summary["mode"] == "sequencial"]
    cg = summary[summary["mode"] == "callgrind"]
    keys = set(zip(seq.n, seq.steps)) & set(zip(cg.n, cg.steps))
    if not keys:
        print("Comparação normal/Callgrind não gerada: faltam medições dos dois modos "
              "para a mesma combinação N e passos.")
        return
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for n, steps in sorted(keys):
        a = seq[(seq.n == n) & (seq.steps == steps)].iloc[0]
        b = cg[(cg.n == n) & (cg.steps == steps)].iloc[0]
        ax.scatter([f"N={int(n)}, S={int(steps)}"] * 2,
                   [a["mean"], b["mean"]], s=75,
                   label=f"Sequencial / Callgrind — N={int(n)}, S={int(steps)}")
        ax.plot([f"N={int(n)}, S={int(steps)}"] * 2, [a["mean"], b["mean"]], alpha=.5)
    ax.set(title="Tempo de parede: execução normal × instrumentada",
           xlabel="Entrada idêntica", ylabel="Tempo de parede (s)")
    ax.grid(True, axis="y", alpha=.3)
    ax.legend(fontsize=8)
    save(fig, "03_comparacao_sequencial_callgrind")
    print("ATENÇÃO: tempo com Valgrind inclui sobrecarga de instrumentação; "
          "não representa o tempo normal do algoritmo.")

def plot_hotspots():
    df = load_csv("callgrind_regioes.csv")
    if df is None or df.empty:
        return
    df = df.sort_values("percent_total", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(df["region"], df["percent_total"])
    ax.set(title="Principais regiões por instruções próprias — Callgrind (N=500, S=10)",
           xlabel="Participação nas instruções totais (%)", ylabel="Região do código")
    ax.grid(True, axis="x", alpha=.3)
    for i, v in enumerate(df["percent_total"]):
        ax.text(v + .5, i, f"{v:.2f}%", va="center")
    save(fig, "04_hotspots_callgrind")

def plot_cache():
    df = load_csv("callgrind_eventos.csv")
    if df is None or df.empty:
        return
    cache = df[df["category"] == "cache"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(cache["event"], cache["count"])
    ax.set(title="Eventos simulados de cache — Callgrind",
           xlabel="Evento", ylabel="Quantidade de eventos")
    ax.ticklabel_format(axis="y", style="plain")
    ax.grid(True, axis="y", alpha=.3)
    save(fig, "05_cache_misses_callgrind")

def plot_branches():
    df = load_csv("callgrind_eventos.csv")
    if df is None or df.empty:
        return
    br = df[df["category"] == "branch"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(br["event"], br["count"])
    ax.set(title="Eventos de desvio simulados — Callgrind",
           xlabel="Evento", ylabel="Quantidade de eventos")
    ax.ticklabel_format(axis="y", style="plain")
    ax.grid(True, axis="y", alpha=.3)
    save(fig, "06_desvios_callgrind")

def main():
    plot_scaling()
    plot_boxplot()
    plot_runtime_comparison()
    plot_hotspots()
    plot_cache()
    plot_branches()
    print(f"\nGráficos disponíveis em: {OUT}")

if __name__ == "__main__":
    main()
