#!/usr/bin/env python3
"""
Análise de desempenho do projeto N-body.

Entrada esperada (CSV):
version,parallelism,workers,N,steps,rep,time_seconds,timestamp

Exemplo:
python3 scripts/analyze_benchmark.py \
    --input results/raw/benchmark_20261202_170323.csv

Dependências:
    python3 -m pip install pandas matplotlib numpy
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


REQUIRED_COLUMNS = {
    "version", "parallelism", "workers", "N", "steps",
    "rep", "time_seconds"
}

VERSION_ORDER = [
    "sequential",
    "optimized",
    "openmp",
    "openmp_optimized",
    "mpi",
    "mpi_optimized",
    "cuda",
    "cuda_optimized"
]

VERSION_LABELS = {
    "sequential": "Sequencial original",
    "optimized": "Sequencial otimizada",
    "openmp": "OpenMP",
    "openmp_optimized": "OpenMP otimizado",
    "mpi": "MPI",
    "mpi_optimized": "MPI otimizado",
    "cuda": "CUDA",
    "cuda_optimized": "CUDA otimizado"
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Gera tabelas e gráficos de desempenho do N-body."
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Caminho do CSV bruto produzido pelo benchmark."
    )
    parser.add_argument(
        "--output", "-o", default="results/analysis",
        help="Diretório onde tabelas e gráficos serão salvos."
    )
    parser.add_argument(
        "--boxplot-n", type=int, default=None,
        help="Tamanho N usado no boxplot. Padrão: maior N disponível."
    )
    parser.add_argument(
        "--steps", type=int, default=None,
        help="Filtra uma quantidade específica de passos."
    )
    parser.add_argument(
        "--max-n", type=int, default=None,
        help="Analisa apenas medições com N menor ou igual a este valor."
    )
    parser.add_argument(
        "--baseline", default="sequential",
        help="Versão sequencial de referência para speedup total."
    )
    parser.add_argument(
        "--max-workers", type=int, default=None,
        help="Workers usados nos gráficos comparativos de tempo. "
             "Padrão: maior quantidade disponível."
    )
    return parser.parse_args()


def safe_filename(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def load_data(csv_path: Path, steps_filter=None, max_n=None) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV não encontrado: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            "O CSV não possui as colunas obrigatórias: "
            + ", ".join(sorted(missing))
        )

    for col in ["workers", "N", "steps", "rep", "time_seconds"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[
        "version", "parallelism", "workers", "N", "steps", "rep",
        "time_seconds"
    ]).copy()

    df["workers"] = df["workers"].astype(int)
    df["N"] = df["N"].astype(int)
    df["steps"] = df["steps"].astype(int)
    df["rep"] = df["rep"].astype(int)

    if steps_filter is not None:
        df = df[df["steps"] == steps_filter].copy()

    if max_n is not None:
        df = df[df["N"] <= max_n].copy()

    if df.empty:
        raise ValueError("Não há medições válidas após os filtros.")

    if (df["time_seconds"] <= 0).any():
        bad = int((df["time_seconds"] <= 0).sum())
        raise ValueError(
            f"Foram encontrados {bad} tempos menores ou iguais a zero."
        )

    return df


def ordered_versions(df):
    found = list(df["version"].dropna().unique())
    return [v for v in VERSION_ORDER if v in found] + [
        v for v in found if v not in VERSION_ORDER
    ]


def summarize(df):
    keys = ["version", "parallelism", "workers", "N", "steps"]
    summary = (
        df.groupby(keys)["time_seconds"]
        .agg(
            samples="count",
            mean_seconds="mean",
            median_seconds="median",
            std_seconds="std",
            min_seconds="min",
            q1_seconds=lambda x: x.quantile(0.25),
            q3_seconds=lambda x: x.quantile(0.75),
            max_seconds="max",
        )
        .reset_index()
    )
    summary["std_seconds"] = summary["std_seconds"].fillna(0.0)
    summary["cv_percent"] = np.where(
        summary["mean_seconds"] != 0,
        100.0 * summary["std_seconds"] / summary["mean_seconds"],
        np.nan,
    )
    return summary


def find_reference_time(summary, version, n, steps, workers=1):
    rows = summary[
        (summary["version"] == version)
        & (summary["N"] == n)
        & (summary["steps"] == steps)
        & (summary["workers"] == workers)
    ]
    if rows.empty:
        return np.nan
    return float(rows.iloc[0]["mean_seconds"])


def build_speedup_tables(summary, baseline_version):
    """
    Produz:
    1) speedup total: sequencial de referência / tempo da versão;
    2) speedup paralelo: tempo da mesma implementação com 1 worker /
       tempo com p workers;
    3) eficiência: speedup paralelo / p.
    """
    rows = []

    for _, row in summary.iterrows():
        n = int(row["N"])
        steps = int(row["steps"])
        version = row["version"]
        workers = int(row["workers"])
        parallelism = row["parallelism"]
        time_value = float(row["mean_seconds"])

        baseline_time = find_reference_time(
            summary, baseline_version, n, steps, workers=1
        )
        total_speedup = (
            baseline_time / time_value
            if np.isfinite(baseline_time) else np.nan
        )

        if parallelism in ("openmp", "mpi"):
            one_worker_time = find_reference_time(
                summary, version, n, steps, workers=1
            )
            parallel_speedup = (
                one_worker_time / time_value
                if np.isfinite(one_worker_time) else np.nan
            )
            efficiency = (
                parallel_speedup / workers
                if np.isfinite(parallel_speedup) and workers > 0
                else np.nan
            )
            efficiency_percent = (
                efficiency * 100 if np.isfinite(efficiency) else np.nan
            )
        elif parallelism == "cuda":
            parallel_speedup = np.nan
            efficiency = np.nan
            efficiency_percent = np.nan
        else:
            parallel_speedup = 1.0 if workers == 1 else np.nan
            efficiency = 1.0 if workers == 1 else np.nan
            efficiency_percent = 100.0 if workers == 1 else np.nan

        rows.append({
            "version": version,
            "parallelism": parallelism,
            "workers": workers,
            "N": n,
            "steps": steps,
            "mean_seconds": time_value,
            "baseline_version": baseline_version,
            "baseline_seconds": baseline_time,
            "total_speedup_vs_baseline": total_speedup,
            "parallel_speedup_vs_1_worker": parallel_speedup,
            "parallel_efficiency": efficiency,
            "parallel_efficiency_percent": efficiency_percent,
        })

    return pd.DataFrame(rows)


def build_optimization_table(summary):
    pairs = [
        ("sequential", "optimized", "Sequencial"),
        ("openmp", "openmp_optimized", "OpenMP"),
        ("mpi", "mpi_optimized", "MPI"),
        ("cuda", "cuda_optimized", "CUDA"),
    ]
    rows = []

    for base_version, opt_version, label in pairs:
        base = summary[summary["version"] == base_version]
        opt = summary[summary["version"] == opt_version]

        for _, b in base.iterrows():
            match = opt[
                (opt["N"] == b["N"])
                & (opt["steps"] == b["steps"])
                & (opt["workers"] == b["workers"])
            ]
            if match.empty:
                continue

            o = match.iloc[0]
            gain = b["mean_seconds"] / o["mean_seconds"]
            reduction = (
                (b["mean_seconds"] - o["mean_seconds"])
                / b["mean_seconds"] * 100
            )

            rows.append({
                "family": label,
                "original_version": base_version,
                "optimized_version": opt_version,
                "workers": int(b["workers"]),
                "N": int(b["N"]),
                "steps": int(b["steps"]),
                "original_mean_seconds": b["mean_seconds"],
                "optimized_mean_seconds": o["mean_seconds"],
                "optimization_speedup": gain,
                "time_reduction_percent": reduction,
            })

    return pd.DataFrame(rows)


def save_csv(df, path):
    df.to_csv(path, index=False, float_format="%.9f")


def plot_runtime(summary, out_dir, versions, max_workers):
    # Compara cada versão usando o maior número de workers disponível
    # para ela. As versões sequenciais usam workers=1.
    plt.figure(figsize=(11, 7))
    for version in versions:
        sub = summary[summary["version"] == version].copy()
        if sub.empty:
            continue
        if sub["parallelism"].iloc[0] in ("openmp", "mpi"):
            selected_workers = min(
                max_workers, int(sub["workers"].max())
            )
        else:
            selected_workers = 1

        sub = sub[sub["workers"] == selected_workers].sort_values("N")
        if sub.empty:
            continue

        label = VERSION_LABELS.get(version, version)
        if selected_workers > 1:
            label += f" ({selected_workers} workers)"

        plt.plot(
            sub["N"], sub["mean_seconds"],
            marker="o", linewidth=2, label=label
        )

    plt.xlabel("Número de partículas (N)")
    plt.ylabel("Tempo médio (s)")
    plt.title("Tempo de execução por implementação")
    plt.yscale("log")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "01_tempo_execucao.png", dpi=180)
    plt.close()


def plot_total_speedup(speedups, out_dir, versions):
    plt.figure(figsize=(11, 7))
    for version in versions:
        sub = speedups[speedups["version"] == version].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("N")
        # Uma curva por versão; paralelas usam o maior worker disponível.
        if sub["parallelism"].iloc[0] in ("openmp", "mpi"):
            p = int(sub["workers"].max())
            sub = sub[sub["workers"] == p]
            label = f"{VERSION_LABELS.get(version, version)} ({p} workers)"
        else:
            sub = sub[sub["workers"] == 1]
            label = VERSION_LABELS.get(version, version)

        if not sub.empty:
            plt.plot(
                sub["N"], sub["total_speedup_vs_baseline"],
                marker="o", linewidth=2, label=label
            )

    plt.axhline(1, linestyle="--", linewidth=1, label="Referência (1×)")
    plt.xlabel("Número de partículas (N)")
    plt.ylabel("Speedup em relação à versão sequencial original")
    plt.title("Speedup total por implementação")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "02_speedup_total.png", dpi=180)
    plt.close()


def plot_parallel_scaling(summary, speedups, out_dir):
    parallel_versions = [
        v for v in ["openmp", "openmp_optimized", "mpi", "mpi_optimized"]
        if v in set(summary["version"])
    ]
    n_values = sorted(summary["N"].unique())

    for n in n_values:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

        for version in parallel_versions:
            sub = summary[
                (summary["version"] == version) & (summary["N"] == n)
            ].sort_values("workers")
            if not sub.empty:
                axes[0].plot(
                    sub["workers"], sub["mean_seconds"],
                    marker="o", linewidth=2,
                    label=VERSION_LABELS.get(version, version)
                )

            sp = speedups[
                (speedups["version"] == version) & (speedups["N"] == n)
            ].sort_values("workers")
            if not sp.empty:
                axes[1].plot(
                    sp["workers"], sp["parallel_speedup_vs_1_worker"],
                    marker="o", linewidth=2,
                    label=VERSION_LABELS.get(version, version)
                )

        worker_values = sorted(summary["workers"].unique())
        if worker_values:
            axes[1].plot(
                worker_values, worker_values,
                linestyle="--", color="black", alpha=0.65,
                label="Speedup ideal"
            )

        axes[0].set_title(f"Tempo por workers — N={n}")
        axes[0].set_xlabel("Threads / processos")
        axes[0].set_ylabel("Tempo médio (s)")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].set_title(f"Speedup paralelo — N={n}")
        axes[1].set_xlabel("Threads / processos")
        axes[1].set_ylabel("Speedup (T1 / Tp)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        fig.tight_layout()
        fig.savefig(
            out_dir / f"03_escalabilidade_N{n}.png", dpi=180
        )
        plt.close(fig)


def plot_efficiency(speedups, out_dir):
    parallel = speedups[
        speedups["parallelism"].isin(["openmp", "mpi"])
    ].copy()

    for n in sorted(parallel["N"].unique()):
        sub_n = parallel[parallel["N"] == n]
        plt.figure(figsize=(9, 6))

        for version in sub_n["version"].unique():
            sub = sub_n[sub_n["version"] == version].sort_values("workers")
            plt.plot(
                sub["workers"], sub["parallel_efficiency_percent"],
                marker="o", linewidth=2,
                label=VERSION_LABELS.get(version, version)
            )

        plt.axhline(100, linestyle="--", color="black", alpha=0.6)
        plt.xlabel("Threads / processos")
        plt.ylabel("Eficiência paralela (%)")
        plt.title(f"Eficiência paralela — N={n}")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"04_eficiencia_N{n}.png", dpi=180)
        plt.close()


def plot_boxplots(df, out_dir, boxplot_n, steps):
    sub = df[
        (df["N"] == boxplot_n) & (df["steps"] == steps)
    ].copy()

    if sub.empty:
        print(
            f"[AVISO] Sem dados para boxplot N={boxplot_n}, steps={steps}"
        )
        return

    sub["label"] = sub.apply(
        lambda r: (
            f"{VERSION_LABELS.get(r['version'], r['version'])}\n"
            f"{int(r['workers'])} worker(s)"
        ),
        axis=1
    )

    labels = list(sub["label"].drop_duplicates())
    values = [sub.loc[sub["label"] == label, "time_seconds"].values
              for label in labels]

    width = max(12, len(labels) * 0.8)
    plt.figure(figsize=(width, 7))
    plt.boxplot(values, tick_labels=labels, showfliers=True)
    plt.ylabel("Tempo de execução (s)")
    plt.title(
        f"Distribuição dos tempos — N={boxplot_n}, passos={steps}"
    )
    plt.xticks(rotation=35, ha="right")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / f"05_boxplot_N{boxplot_n}.png", dpi=180)
    plt.close()


def plot_optimization(optimization, out_dir):
    if optimization.empty:
        print("[AVISO] Não foi possível montar a comparação das otimizações.")
        return

    # Gráfico de barras: ganho de velocidade (original / otimizado).
    selected_workers = {
        "Sequencial": 1,
        "OpenMP": int(optimization[
            optimization["family"] == "OpenMP"
        ]["workers"].max()) if (optimization["family"] == "OpenMP").any() else 1,
        "MPI": int(optimization[
            optimization["family"] == "MPI"
        ]["workers"].max()) if (optimization["family"] == "MPI").any() else 1,
        "CUDA": 1,
    }

    sub = optimization[
        optimization.apply(
            lambda r: int(r["workers"]) == selected_workers.get(r["family"], 1),
            axis=1
        )
    ].copy()

    if sub.empty:
        return

    n_values = sorted(sub["N"].unique())
    families = ["Sequencial", "OpenMP", "MPI", "CUDA"]
    x = np.arange(len(n_values))
    bar_width = 0.2

    plt.figure(figsize=(12, 7))
    for i, family in enumerate(families):
        fam = sub[sub["family"] == family].set_index("N")
        vals = [
            float(fam.loc[n, "optimization_speedup"])
            if n in fam.index else np.nan
            for n in n_values
        ]
        plt.bar(
            x + (i - (len(families) - 1) / 2) * bar_width, vals, bar_width,
            label=f"{family} (workers={selected_workers[family]})"
        )

    plt.axhline(1, linestyle="--", color="black", alpha=0.6)
    plt.xticks(x, [str(n) for n in n_values])
    plt.xlabel("Número de partículas (N)")
    plt.ylabel("Ganho da otimização (T original / T otimizado)")
    plt.title("Impacto das otimizações")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "06_impacto_otimizacoes.png", dpi=180)
    plt.close()


def main():
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "graficos"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(input_path, args.steps, args.max_n)
    summary = summarize(df)
    versions = ordered_versions(df)

    available_steps = sorted(df["steps"].unique())
    steps = args.steps if args.steps is not None else int(available_steps[0])

    n_box = (
        args.boxplot_n if args.boxplot_n is not None
        else int(df["N"].max())
    )
    max_workers = (
        args.max_workers if args.max_workers is not None
        else int(df["workers"].max())
    )

    speedups = build_speedup_tables(summary, args.baseline)
    optimization = build_optimization_table(summary)
    cuda_comparison = optimization[
        optimization["family"] == "CUDA"
    ].copy()

    # Exporta tabelas.
    save_csv(summary, output_dir / "tabela_estatisticas.csv")
    save_csv(speedups, output_dir / "tabela_speedup_eficiencia.csv")
    save_csv(optimization, output_dir / "tabela_impacto_otimizacoes.csv")
    save_csv(cuda_comparison, output_dir / "tabela_comparacao_cuda.csv")

    # Tabela compacta de médias: uma linha por N e configuração.
    means = summary[
        ["version", "parallelism", "workers", "N", "steps",
         "samples", "mean_seconds", "median_seconds", "std_seconds",
         "cv_percent"]
    ].copy()
    save_csv(means, output_dir / "tabela_tempos_medios.csv")

    # Gráficos.
    plot_runtime(summary, plots_dir, versions, max_workers)
    plot_total_speedup(speedups, plots_dir, versions)
    plot_parallel_scaling(summary, speedups, plots_dir)
    plot_efficiency(speedups, plots_dir)
    plot_boxplots(df, plots_dir, n_box, steps)
    plot_optimization(optimization, plots_dir)

    # Relatório resumido no terminal.
    print("\n==============================================")
    print("ANÁLISE CONCLUÍDA")
    print("==============================================")
    print(f"Arquivo analisado: {input_path}")
    print(f"Quantidade de medições: {len(df)}")
    print(f"Versões: {', '.join(versions)}")
    print(f"Tamanhos N: {', '.join(map(str, sorted(df['N'].unique())))}")
    print(f"Passos: {', '.join(map(str, available_steps))}")
    print(f"Resultados: {output_dir}")
    print(f"Gráficos: {plots_dir}")
    print("\nTabelas geradas:")
    print(" - tabela_tempos_medios.csv")
    print(" - tabela_estatisticas.csv")
    print(" - tabela_speedup_eficiencia.csv")
    print(" - tabela_impacto_otimizacoes.csv")
    print(" - tabela_comparacao_cuda.csv")
    print("\nGráficos gerados:")
    for p in sorted(plots_dir.glob("*.png")):
        print(f" - {p.name}")

    print(
        "\nATENÇÃO: o speedup paralelo é calculado para OpenMP/MPI usando "
        "a mesma implementação com 1 worker. CUDA não possui variação "
        "de workers neste benchmark. O speedup total usa a versão "
        f"'{args.baseline}' com 1 worker. Verifique se todas as versões "
        "executam o mesmo algoritmo e os mesmos parâmetros."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        sys.exit(1)
