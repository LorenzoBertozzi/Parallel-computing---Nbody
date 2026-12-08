#!/usr/bin/env python3
"""
Gera as figuras e tabelas do artigo (N-corpos: sequencial, OpenMP, MPI e CUDA).

Uso:
    python3 scripts/gerar_figuras_artigo.py \
        --input results/raw/benchmark_20261204_152332.csv [outro.csv ...] \
        --output results/artigo

Quando mais de um CSV e informado, para cada combinacao
(versao, workers, N, passos) valem as medicoes do ULTIMO arquivo que a contem.
Isso permite re-executar apenas algumas versoes (ex.: as otimizadas, apos
correcao) e combinar com o benchmark completo anterior.

Escolhas de apresentacao:
  * As figuras principais usam apenas as quatro versoes otimizadas:
    Sequencial, OpenMP (P workers), MPI (P workers) e CUDA.
  * O baseline de speedup e a versao sequencial OTIMIZADA (melhor sequencial).
  * O ganho original -> otimizada aparece em uma tabela/figura separada.

Dependencias: pandas, matplotlib, numpy.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# ---------------------------------------------------------------------------
# Configuracao visual
# ---------------------------------------------------------------------------

# Paleta categorica (ordem fixa, validada para daltonismo) + marcador e
# tracejado como codificacao secundaria (impressao em tons de cinza).
TECNICAS = {
    #  chave        rotulo        cor        marcador  linha
    "seq":    ("Sequencial", "#257de0", "o", "-"),
    "openmp": ("OpenMP",     "#f47230", "s", "--"),
    "mpi":    ("MPI",        "#00b894", "^", "-."),
    "cuda":   ("CUDA",       "#f2a600", "D", ":"),
}

# versao no CSV -> (tecnica, otimizada?)
VERSOES = {
    "sequential":       ("seq", False),
    "optimized":        ("seq", True),
    "openmp":           ("openmp", False),
    "openmp_optimized": ("openmp", True),
    "mpi":              ("mpi", False),
    "mpi_optimized":    ("mpi", True),
    "cuda":             ("cuda", False),
    "cuda_optimized":   ("cuda", True),
}

# Rampa sequencial (azul, claro -> escuro) para codificar N quando N e a serie.
RAMPA_N = ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"]

TINTA = "#191919"
TINTA_2 = "#666666"
GRADE = "#e6e6e6"

LARGURA_COLUNA = 6.3  # polegadas (~16 cm, largura de texto do modelo SBC)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.edgecolor": TINTA_2,
    "axes.labelcolor": TINTA,
    "xtick.color": TINTA_2,
    "ytick.color": TINTA_2,
    "text.color": TINTA,
    "axes.grid": True,
    "grid.color": GRADE,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
    "lines.markersize": 5,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------

def carregar(caminhos: list[str], passos: int | None) -> pd.DataFrame:
    chave = ["version", "workers", "N", "steps"]
    df = None
    for c in caminhos:
        novo = pd.read_csv(c)
        novo["arquivo"] = Path(c).name
        if df is None:
            df = novo
            continue
        # remove do acumulado as combinacoes que o arquivo novo re-mediu
        idx_novo = pd.MultiIndex.from_frame(novo[chave].drop_duplicates())
        manter = ~pd.MultiIndex.from_frame(df[chave]).isin(idx_novo)
        df = pd.concat([df[manter], novo], ignore_index=True)

    df = df[df["version"].isin(VERSOES)].copy()
    if passos is not None:
        df = df[df["steps"] == passos]
    if df["steps"].nunique() != 1:
        raise SystemExit(
            f"Mais de um valor de passos nos dados {sorted(df['steps'].unique())};"
            " use --steps para escolher um."
        )
    df["tecnica"] = df["version"].map(lambda v: VERSOES[v][0])
    df["otimizada"] = df["version"].map(lambda v: VERSOES[v][1])
    return df


def estatisticas(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["version", "tecnica", "otimizada", "workers", "N"])["time_seconds"]
    st = g.agg(n="size", media="mean", desvio="std", mediana="median",
               minimo="min", maximo="max").reset_index()
    st["cv_pct"] = 100 * st["desvio"] / st["media"]
    # IC 95% (t de Student aproximado pela normal para n >= 30)
    st["ic95"] = 1.96 * st["desvio"] / np.sqrt(st["n"])
    return st


def principais(st: pd.DataFrame, workers: int) -> pd.DataFrame:
    """Uma linha por (tecnica, N) com a versao otimizada e P workers (CPU)."""
    sel = st[st["otimizada"]].copy()
    cpu_par = sel["tecnica"].isin(["openmp", "mpi"])
    sel = sel[(~cpu_par) | (sel["workers"] == workers)]
    return sel


# ---------------------------------------------------------------------------
# Modelos: Amdahl, Karp-Flatt, custo fixo da GPU
# ---------------------------------------------------------------------------

def ajuste_amdahl(tempos: pd.Series, pmax: int | None) -> float | None:
    """Fracao paralela f da Lei de Amdahl, T(p) = T1 * ((1 - f) + f / p).

    Ajuste por minimos quadrados de T(p) = a + b/p usando p <= pmax (ex.: so
    ate o numero de nucleos fisicos, onde o modelo vale). f = b / (a + b).
    """
    t = tempos[tempos.index <= pmax] if pmax else tempos
    if len(t) < 2:
        return None
    p = t.index.values.astype(float)
    a, b = np.linalg.lstsq(np.vstack([np.ones_like(p), 1 / p]).T, t.values,
                           rcond=None)[0]
    return float(b / (a + b))


def speedup_amdahl(f: float, p):
    return 1 / ((1 - f) + f / np.asarray(p, dtype=float))


def karp_flatt(s: float, p: int) -> float:
    """Fracao serial determinada experimentalmente (Karp & Flatt, 1990)."""
    return (1 / s - 1 / p) / (1 - 1 / p)


def ajuste_quadratico(ns, ts):
    """T(N) = a + b * N^2  ->  (a, b, R^2)."""
    x = np.asarray(ns, dtype=float) ** 2
    y = np.asarray(ts, dtype=float)
    b, a = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (a + b * x)) ** 2) / np.sum((y - y.mean()) ** 2)
    return float(a), float(b), float(r2)


def cruzamento(gpu, cpu):
    """N em que a + b N^2 (GPU) = c + d N^2 (CPU); None se nao houver."""
    (a, b, _), (c, d, _) = gpu, cpu
    if d <= b or a <= c:
        return None
    return float(np.sqrt((a - c) / (d - b)))


# ---------------------------------------------------------------------------
# Utilidades de figura
# ---------------------------------------------------------------------------

def salvar(fig, pasta: Path, nome: str):
    for ext in ("pdf", "png"):
        fig.savefig(pasta / f"{nome}.{ext}")
    plt.close(fig)
    print(f"  figura: {nome}.pdf/.png")


def rotulos_diretos(ax, itens, gap_pt=10):
    """Rotula o fim de cada serie, afastando verticalmente rotulos proximos.

    itens: lista de (x, y, texto). Chamar depois de fixar escalas e limites.
    """
    ax.set_ylim(ax.get_ylim())
    dpi = ax.figure.dpi
    pts = [(ax.transData.transform((x, y))[1] * 72 / dpi, x, y, t)
           for x, y, t in itens]
    pts.sort()
    pos = []
    for py, *_ in pts:
        pos.append(max(py, pos[-1] + gap_pt) if pos else py)
    # recentraliza o grupo para nao empurrar tudo para cima
    desloc = np.mean([p - q[0] for p, q in zip(pos, pts)])
    for p, (py, x, y, t) in zip(pos, pts):
        ax.annotate(t, (x, y), xytext=(6, p - py - desloc),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=8, color=TINTA)


def eixo_n(ax, ns):
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("Número de corpos (N)")


def fmt_sig(v, sig=3):
    """Formata com `sig` algarismos significativos e virgula decimal."""
    if v == 0 or not np.isfinite(v):
        return fmt_num(v, 0)
    casas = max(0, sig - 1 - int(np.floor(np.log10(abs(v)))))
    return fmt_num(v, casas)


def fmt_num(v, casas=2):
    return f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def fig_tempo(pr: pd.DataFrame, pasta: Path, workers: int):
    fig, ax = plt.subplots(figsize=(LARGURA_COLUNA * 0.62, 3.0))
    ns = sorted(pr["N"].unique())
    rot = []
    for tec, (nome, cor, mk, ls) in TECNICAS.items():
        d = pr[pr["tecnica"] == tec].sort_values("N")
        if d.empty:
            continue
        ax.errorbar(d["N"], d["media"], yerr=d["ic95"], color=cor, marker=mk,
                    ls=ls, capsize=0, elinewidth=0.8,
                    label=nome if tec in ("seq", "cuda") else f"{nome} ({workers})")
        rot.append((d["N"].iloc[-1], d["media"].iloc[-1], nome))

    # referencia O(N^2) ancorada no sequencial em N maximo
    seq = pr[pr["tecnica"] == "seq"].sort_values("N")
    if not seq.empty:
        n_ref = np.array([ns[0], ns[-1]], dtype=float)
        t_ref = seq["media"].iloc[-1] * (n_ref / ns[-1]) ** 2
        ax.plot(n_ref, t_ref, color=TINTA_2, lw=0.8, ls=(0, (1, 2)), zorder=0,
                label=r"Referência $\propto N^2$")

    eixo_n(ax, ns)
    ax.set_yscale("log")
    ax.set_ylabel("Tempo médio (s)")
    ax.legend(loc="upper left")
    ax.set_xlim(ns[0] * 0.8, ns[-1] * 2.6)
    rotulos_diretos(ax, rot)
    salvar(fig, pasta, "fig1_tempo_execucao")


def fig_speedup(pr: pd.DataFrame, pasta: Path, workers: int):
    base = pr[pr["tecnica"] == "seq"].set_index("N")["media"]
    fig, ax = plt.subplots(figsize=(LARGURA_COLUNA * 0.62, 3.0))
    ns = sorted(pr["N"].unique())
    rot = []
    for tec in ("openmp", "mpi", "cuda"):
        nome, cor, mk, ls = TECNICAS[tec]
        d = pr[pr["tecnica"] == tec].set_index("N").sort_index()
        if d.empty:
            continue
        s = base.reindex(d.index) / d["media"]
        ax.plot(s.index, s.values, color=cor, marker=mk, ls=ls,
                label=nome if tec == "cuda" else f"{nome} ({workers})")
        rot.append((s.index[-1], s.values[-1],
                    f"{nome}: {fmt_num(s.values[-1], 1)}×"))
    ax.axhline(1, color=TINTA_2, lw=0.8, ls=(0, (1, 2)), zorder=0)
    eixo_n(ax, ns)
    ax.set_yscale("log")
    ax.set_ylabel("Speedup sobre o sequencial otimizado")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:g}"))
    ax.legend(loc="upper left")
    ax.set_xlim(ns[0] * 0.8, ns[-1] * 3.4)
    rotulos_diretos(ax, rot)
    salvar(fig, pasta, "fig2_speedup")


def fig_escalabilidade(st: pd.DataFrame, pasta: Path, ns_escala: list[int],
                       nucleos: int | None, otimizada: bool = True):
    sel = st[(st["otimizada"] == otimizada) & st["tecnica"].isin(["openmp", "mpi"])]
    ws = sorted(sel["workers"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(LARGURA_COLUNA, 2.7), sharey=True)
    cores = RAMPA_N[-len(ns_escala):]
    for ax, tec in zip(axes, ("openmp", "mpi")):
        nome = TECNICAS[tec][0]
        d = sel[sel["tecnica"] == tec]
        for n, cor in zip(ns_escala, cores):
            dn = d[d["N"] == n].set_index("workers").sort_index()
            if dn.empty or 1 not in dn.index:
                continue
            s = dn.loc[1, "media"] / dn["media"]
            ax.plot(s.index, s.values, color=cor, marker="o",
                    label=f"N = {n}")
        ax.plot(ws, ws, color=TINTA_2, lw=0.8, ls=(0, (4, 3)), zorder=0,
                label="Ideal")
        # Amdahl ajustado no maior N, so com p <= nucleos fisicos
        dn = d[d["N"] == ns_escala[-1]].set_index("workers")["media"].sort_index()
        f = ajuste_amdahl(dn, nucleos)
        if f is not None:
            pp = np.linspace(1, ws[-1], 100)
            ax.plot(pp, speedup_amdahl(f, pp), color=cores[-1], lw=0.9,
                    ls=(0, (1, 1.5)), zorder=1, label="Amdahl (maior N)")
            ax.annotate(f"Amdahl\n$f$ = {fmt_num(f, 3)}",
                        (ws[-1], speedup_amdahl(f, ws[-1])), xytext=(0, -6),
                        textcoords="offset points", ha="right", va="top",
                        fontsize=7, color=TINTA,
                        bbox=dict(fc="white", ec="none", pad=0.5))
        if nucleos:
            ax.axvline(nucleos, color=TINTA_2, lw=0.6, ls=(0, (1, 2)), zorder=0)
            ax.annotate(f"{nucleos} núcleos\nfísicos", (nucleos, 1),
                        xytext=(-3, 0), textcoords="offset points",
                        ha="right", va="bottom", fontsize=7, color=TINTA_2)
        ax.set_title(nome)
        ax.set_xticks(ws)
        ax.set_xlabel("Threads" if tec == "openmp" else "Processos")
    axes[0].set_ylabel("Speedup ($T_1 / T_p$)")
    axes[1].legend(loc="upper left")
    salvar(fig, pasta, "fig3_escalabilidade")


def fig_boxplot(df: pd.DataFrame, pasta: Path, workers: int):
    """Dispersao das 30 repeticoes: desvio relativo a mediana (%).

    Os tempos variam 4-5 ordens de grandeza entre versoes e N; em segundos as
    caixas colapsam em linhas. Normalizar pela mediana de cada configuracao
    mostra a variabilidade de forma comparavel.
    """
    d = df[df["otimizada"]].copy()
    cpu_par = d["tecnica"].isin(["openmp", "mpi"])
    d = d[(~cpu_par) | (d["workers"] == workers)]
    med = d.groupby(["tecnica", "N"])["time_seconds"].transform("median")
    d["desvio_pct"] = 100 * (d["time_seconds"] - med) / med
    ns = sorted(d["N"].unique())

    lim = (-12, 32)
    fig, axes = plt.subplots(2, 2, figsize=(LARGURA_COLUNA, 4.2),
                             sharex=True, sharey=True)
    for ax, (tec, (nome, cor, _, _)) in zip(axes.flat, TECNICAS.items()):
        dados = [d[(d["tecnica"] == tec) & (d["N"] == n)]["desvio_pct"].values
                 for n in ns]
        bp = ax.boxplot(dados, positions=range(len(ns)), widths=0.55,
                        patch_artist=True, whis=1.5,
                        medianprops=dict(color=TINTA, lw=1.2),
                        whiskerprops=dict(color=TINTA_2, lw=0.8),
                        capprops=dict(color=TINTA_2, lw=0.8),
                        flierprops=dict(marker="o", ms=3, mfc="none",
                                        mec=TINTA_2, mew=0.6))
        for caixa in bp["boxes"]:
            caixa.set(facecolor=cor, alpha=0.55, edgecolor=TINTA_2, lw=0.8)
        ax.axhline(0, color=TINTA_2, lw=0.6, zorder=0)
        ax.set_ylim(*lim)
        # pontos fora da escala: seta na borda + valor maximo
        for i, v in enumerate(dados):
            fora = v[v > lim[1]]
            if len(fora):
                ax.annotate(f"+{fora.max():.0f}%" + (f" ({len(fora)})" if len(fora) > 1 else ""),
                            (i, lim[1]), xytext=(0, -2), textcoords="offset points",
                            ha="center", va="top", fontsize=7, color=TINTA)
                ax.plot([i], [lim[1]], marker="^", ms=4, color=TINTA_2,
                        clip_on=False)
        titulo = nome if tec in ("seq", "cuda") else f"{nome} ({workers})"
        ax.set_title(titulo)
        ax.set_xticks(range(len(ns)))
        ax.set_xticklabels([str(n) for n in ns])
    for ax in axes[1]:
        ax.set_xlabel("Número de corpos (N)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Desvio da mediana (%)")
    fig.tight_layout()
    salvar(fig, pasta, "fig4_boxplot_variabilidade")


def fig_otimizacoes(st: pd.DataFrame, pasta: Path, workers: int, n_ref: int):
    linhas = []
    for tec, (nome, cor, _, _) in TECNICAS.items():
        w = workers if tec in ("openmp", "mpi") else 1
        d = st[(st["tecnica"] == tec) & (st["workers"] == w) & (st["N"] == n_ref)]
        if d["otimizada"].nunique() < 2:
            continue
        orig = d[~d["otimizada"]]["media"].iloc[0]
        otim = d[d["otimizada"]]["media"].iloc[0]
        rot = nome if w == 1 else f"{nome} ({w})"
        linhas.append((rot, orig / otim))
    if not linhas:
        return
    fig, ax = plt.subplots(figsize=(LARGURA_COLUNA * 0.55, 1.9))
    nomes = [l[0] for l in linhas][::-1]
    ganhos = [l[1] for l in linhas][::-1]
    ax.barh(nomes, ganhos, height=0.55, color=TECNICAS["seq"][1])
    for y, g in enumerate(ganhos):
        ax.annotate(f"{fmt_num(g, 2)}×", (g, y), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8)
    ax.axvline(1, color=TINTA_2, lw=0.8, ls=(0, (1, 2)))
    ax.set_xlabel("Ganho da otimização ($T_{orig} / T_{otim}$), N = "
                  + str(n_ref))
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(ganhos) * 1.2)
    salvar(fig, pasta, "fig5_impacto_otimizacoes")


def fig_cuda_custo_fixo(pr: pd.DataFrame, pasta: Path):
    d = pr[pr["tecnica"] == "cuda"].sort_values("N")
    if len(d) < 3:
        return
    a, b, r2 = ajuste_quadratico(d["N"], d["media"])
    nome, cor, mk, _ = TECNICAS["cuda"]
    x = d["N"].values.astype(float) ** 2 / 1e6
    fig, ax = plt.subplots(figsize=(LARGURA_COLUNA * 0.55, 2.4))
    xx = np.linspace(0, x.max() * 1.05, 50)
    ax.plot(xx, 1e3 * (a + b * xx * 1e6), color=TINTA_2, lw=0.9,
            ls=(0, (4, 3)), zorder=1,
            label=f"$T = a + bN^2$ ($R^2$ = {fmt_num(r2, 3)})")
    ax.errorbar(x, 1e3 * d["media"], yerr=1e3 * d["ic95"], color=cor, marker=mk,
                ls="none", capsize=0, label=f"{nome} (medido)", zorder=2)
    ax.axhline(1e3 * a, color=TINTA_2, lw=0.6, ls=(0, (1, 2)), zorder=0)
    ax.annotate(f"custo fixo $a$ ≈ {a * 1e3:.0f} ms", (x.max() * 0.98, 1e3 * a),
                xytext=(0, -4), textcoords="offset points", ha="right",
                va="top", fontsize=7.5, color=TINTA)
    for xi, n, t in zip(x, d["N"], d["media"]):
        if n >= 2000:
            ultimo = n == d["N"].max()
            ax.annotate(f"N = {n}", (xi, 1e3 * t),
                        xytext=(0, 8) if ultimo else (8, 0),
                        textcoords="offset points", ha="right" if ultimo else "left",
                        va="bottom" if ultimo else "center", fontsize=7, color=TINTA_2,
                        bbox=dict(fc="white", ec="none", pad=0.5))
    ax.set_xlabel("Pares de interação por passo, $N^2$ (milhões)")
    ax.set_ylabel("Tempo médio (ms)")
    ax.set_ylim(0, None)
    ax.set_xlim(0, None)
    ax.legend(loc="lower right")
    salvar(fig, pasta, "fig7_cuda_custo_fixo")


# ---------------------------------------------------------------------------
# Callgrind
# ---------------------------------------------------------------------------

RE_CG = re.compile(r"callgrind_(?P<versao>.+)_N(?P<n>\d+)_S(?P<s>\d+)_(?P<ts>\d{8}_\d{6})\.txt$")
RE_TOTAL = re.compile(r"^\s*([\d,]+)\s+\(100\.0%\)\s+PROGRAM TOTALS", re.M)
RE_COMPUTE = re.compile(
    r"^\s*([\d,]+)\s+\([\d.]+%\)\s+\S*compute_accelerations\S*\s+\[", re.M)


def ler_callgrind(pasta: Path) -> pd.DataFrame:
    regs = []
    for f in sorted(pasta.glob("callgrind_*.txt")):
        m = RE_CG.search(f.name)
        if not m or m["versao"] not in VERSOES:
            continue
        txt = f.read_text(errors="replace")
        tot = RE_TOTAL.search(txt)
        if not tot:
            continue
        comp = [int(x.replace(",", "")) for x in RE_COMPUTE.findall(txt)]
        regs.append(dict(version=m["versao"], N=int(m["n"]), passos=int(m["s"]),
                         timestamp=m["ts"], arquivo=f.name,
                         ir_total=int(tot.group(1).replace(",", "")),
                         ir_compute=max(comp) if comp else np.nan))
    cg = pd.DataFrame(regs)
    if cg.empty:
        return cg
    # para cada (versao, N, passos), a execucao mais recente
    cg = (cg.sort_values("timestamp")
            .groupby(["version", "N", "passos"], as_index=False).last())
    cg["tecnica"] = cg["version"].map(lambda v: VERSOES[v][0])
    cg["otimizada"] = cg["version"].map(lambda v: VERSOES[v][1])
    cg["pct_compute"] = 100 * cg["ir_compute"] / cg["ir_total"]
    return cg


def fig_callgrind(cg: pd.DataFrame, pasta: Path, n: int, passos: int):
    d = cg[(cg["N"] == n) & (cg["passos"] == passos)]
    if d.empty:
        return
    tecs = [t for t in TECNICAS if t in set(d["tecnica"])]
    fig, ax = plt.subplots(figsize=(LARGURA_COLUNA * 0.6, 2.2))
    y = np.arange(len(tecs))[::-1]
    h = 0.36
    serie = [(False, "Original", "#84b9f3"), (True, "Otimizada", "#1b64be")]
    for k, (otim, rot, cor) in enumerate(serie):
        vals = []
        for t in tecs:
            v = d[(d["tecnica"] == t) & (d["otimizada"] == otim)]["ir_total"]
            vals.append(v.iloc[0] / 1e6 if not v.empty else np.nan)
        pos = y + (h / 2 + 0.02) * (1 if k == 0 else -1)
        ax.barh(pos, vals, height=h, color=cor, label=rot)
        for p, v in zip(pos, vals):
            if not np.isnan(v):
                ax.annotate(fmt_num(v, 0), (v, p), xytext=(3, 0),
                            textcoords="offset points", va="center", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels([TECNICAS[t][0] for t in tecs])
    ax.set_xlabel(f"Instruções executadas (milhões de Ir), N = {n}, {passos} passos")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_xlim(0, d["ir_total"].max() / 1e6 * 1.15)
    salvar(fig, pasta, "fig6_callgrind_instrucoes")


# ---------------------------------------------------------------------------
# Tabelas (CSV + LaTeX booktabs)
# ---------------------------------------------------------------------------

def salvar_tabela(df: pd.DataFrame, pasta: Path, nome: str, latex: str):
    df.to_csv(pasta / f"{nome}.csv", index=False)
    (pasta / f"{nome}.tex").write_text(latex, encoding="utf-8")
    print(f"  tabela: {nome}.csv/.tex")


def latex_tabela(cab: list[str], linhas: list[list[str]], alin: str,
                 legenda: str, rotulo: str) -> str:
    corpo = "\n".join("    " + " & ".join(l) + r" \\" for l in linhas)
    return (
        "\\begin{table}[htb]\n\\centering\n\\small\n"
        f"\\caption{{{legenda}}}\n\\label{{{rotulo}}}\n"
        f"\\begin{{tabular}}{{{alin}}}\n\\toprule\n"
        "    " + " & ".join(cab) + " \\\\\n\\midrule\n"
        f"{corpo}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n"
    )


def tabelas(st, pr, cg, pasta: Path, workers: int, ns_escala: list[int],
            passos: int, nucleos: int | None, otim_escala: bool):
    n_escala = max(ns_escala)
    ns = sorted(pr["N"].unique())
    nomes = {t: (v[0] if t in ("seq", "cuda") else f"{v[0]} ({workers})")
             for t, v in TECNICAS.items()}

    # T1 - tempo medio +- desvio
    t1 = pr.pivot_table(index="N", columns="tecnica", values=["media", "desvio"])
    linhas, csv = [], []
    for n in ns:
        cel = [str(n)]
        reg = {"N": n}
        for t in TECNICAS:
            m, s = t1.loc[n, ("media", t)], t1.loc[n, ("desvio", t)]
            cel.append(f"{fmt_sig(m, 3)} $\\pm$ {fmt_sig(s, 2)}")
            reg[f"{t}_media_s"], reg[f"{t}_desvio_s"] = m, s
        linhas.append(cel)
        csv.append(reg)
    salvar_tabela(pd.DataFrame(csv), pasta, "tab1_tempos",
                  latex_tabela(["$N$"] + [nomes[t] for t in TECNICAS], linhas,
                               "r" + "r" * len(TECNICAS),
                               f"Tempo médio de execução (s) $\\pm$ desvio-padrão "
                               f"(30 repetições, {passos} passos).", "tab:tempos"))

    # T2 - speedup sobre o sequencial otimizado
    base = pr[pr["tecnica"] == "seq"].set_index("N")["media"]
    linhas, csv = [], []
    for n in ns:
        cel, reg = [str(n)], {"N": n}
        for t in ("openmp", "mpi", "cuda"):
            v = base[n] / pr[(pr["tecnica"] == t) & (pr["N"] == n)]["media"].iloc[0]
            cel.append(fmt_num(v, 2))
            reg[f"speedup_{t}"] = v
        linhas.append(cel)
        csv.append(reg)
    salvar_tabela(pd.DataFrame(csv), pasta, "tab2_speedup",
                  latex_tabela(["$N$"] + [nomes[t] for t in ("openmp", "mpi", "cuda")],
                               linhas, "rrrr",
                               "Speedup em relação à versão sequencial otimizada.",
                               "tab:speedup"))

    # T3 - escalabilidade forte (speedup e eficiencia) em N = n_escala
    sel = st[st["otimizada"] & st["tecnica"].isin(["openmp", "mpi"]) &
             (st["N"] == n_escala)]
    ws = sorted(sel["workers"].unique())
    linhas, csv = [], []
    for w in ws:
        cel, reg = [str(w)], {"workers": w}
        for t in ("openmp", "mpi"):
            d = sel[sel["tecnica"] == t].set_index("workers")["media"]
            s = d[1] / d[w]
            cel += [fmt_num(d[w], 2), fmt_num(s, 2), fmt_num(100 * s / w, 1)]
            reg.update({f"{t}_tempo_s": d[w], f"{t}_speedup": s,
                        f"{t}_eficiencia_pct": 100 * s / w})
        linhas.append(cel)
        csv.append(reg)
    cab = ["$p$", "OpenMP $T_p$ (s)", "$S_p$", "$E_p$ (\\%)",
           "MPI $T_p$ (s)", "$S_p$", "$E_p$ (\\%)"]
    salvar_tabela(pd.DataFrame(csv), pasta, "tab3_escalabilidade",
                  latex_tabela(cab, linhas, "rrrrrrr",
                               f"Escalabilidade forte das versões otimizadas para "
                               f"$N = {n_escala}$.",
                               "tab:escalabilidade"))

    # T4 - impacto das otimizacoes (todas as N)
    linhas, csv = [], []
    for t in TECNICAS:
        w = workers if t in ("openmp", "mpi") else 1
        d = st[(st["tecnica"] == t) & (st["workers"] == w)]
        piv = d.pivot_table(index="N", columns="otimizada", values="media")
        if piv.shape[1] < 2:
            continue
        g = piv[False] / piv[True]
        linhas.append([nomes[t]] + [fmt_num(g[n], 2) for n in ns])
        csv += [{"tecnica": nomes[t], "N": n, "original_s": piv.loc[n, False],
                 "otimizada_s": piv.loc[n, True], "ganho": g[n]} for n in ns]
    salvar_tabela(pd.DataFrame(csv), pasta, "tab4_impacto_otimizacoes",
                  latex_tabela(["Versão"] + [str(n) for n in ns],
                               linhas, "l" + "r" * len(ns),
                               "Ganho da otimização ($T_{orig}/T_{otim}$) por $N$.",
                               "tab:otimizacoes"))

    # T5 - callgrind
    if cg is not None and not cg.empty:
        linhas = []
        ordem = [v for v in VERSOES if v in set(cg["version"])]
        cgo = cg.set_index("version").loc[ordem].reset_index()
        for _, r in cgo.iterrows():
            nome = TECNICAS[r["tecnica"]][0] + (" otimizada" if r["otimizada"] else "")
            pc = "--" if np.isnan(r["pct_compute"]) else fmt_num(r["pct_compute"], 2)
            linhas.append([nome, f"{r['N']}", f"{r['passos']}",
                           fmt_num(r["ir_total"] / 1e6, 1), pc])
        salvar_tabela(
            cgo[["version", "N", "passos", "ir_total", "ir_compute",
                 "pct_compute", "arquivo"]],
            pasta, "tab5_callgrind",
            latex_tabela(["Versão", "$N$", "Passos", "Ir ($\\times 10^6$)",
                          "\\% em \\texttt{compute\\_accelerations}"],
                         linhas, "lrrrr",
                         "Instruções executadas (Callgrind, 1 thread/processo).",
                         "tab:callgrind"))

    # T6 - eficiencia, Karp-Flatt e Amdahl por N
    linhas, csv = [], []
    sel = st[(st["otimizada"] == otim_escala) & st["tecnica"].isin(["openmp", "mpi"])]
    ws = sorted(w for w in sel["workers"].unique() if w > 1)
    for t in ("openmp", "mpi"):
        for n in ns_escala:
            d = sel[(sel["tecnica"] == t) & (sel["N"] == n)].set_index("workers")["media"]
            if 1 not in d.index:
                continue
            f = ajuste_amdahl(d.sort_index(), nucleos)
            cel = [TECNICAS[t][0], str(n)]
            for w in ws:
                s_ = d[1] / d[w]
                e, kf = 100 * s_ / w, karp_flatt(s_, w)
                cel.append(f"{fmt_num(e, 1)} ({fmt_num(kf, 3)})")
                csv.append({"tecnica": t, "N": n, "workers": w, "speedup": s_,
                            "eficiencia_pct": e, "karp_flatt": kf,
                            "amdahl_f": f})
            cel.append("--" if f is None else fmt_num(f, 3))
            linhas.append(cel)
    variante = "otimizadas" if otim_escala else "originais"
    salvar_tabela(pd.DataFrame(csv), pasta, "tab6_eficiencia_karpflatt",
                  latex_tabela(["Versão", "$N$"] + [f"$p={w}$" for w in ws]
                               + ["$f$ (Amdahl)"], linhas,
                               "lr" + "r" * len(ws) + "r",
                               f"Eficiência $E_p$ (\\%) e, entre parênteses, fração "
                               f"serial de Karp-Flatt $e$ das versões {variante}. "
                               f"$f$: fração paralela ajustada pela Lei de Amdahl "
                               f"com $p \\le {nucleos}$.",
                               "tab:eficiencia"))

    # T7 - custo fixo da GPU e ponto de cruzamento com a CPU
    linhas, csv = [], []
    cpu = {}
    for t, rot in (("seq", "Sequencial"), ("openmp", f"OpenMP ({workers})")):
        d = pr[pr["tecnica"] == t].sort_values("N")
        cpu[rot] = ajuste_quadratico(d["N"], d["media"])
    for otim in (False, True):
        d = st[(st["tecnica"] == "cuda") & (st["otimizada"] == otim)].sort_values("N")
        if len(d) < 3:
            continue
        g = ajuste_quadratico(d["N"], d["media"])
        cz = {rot: cruzamento(g, c) for rot, c in cpu.items()}
        nome = "CUDA" + (" otimizada" if otim else " original")
        linhas.append([nome, fmt_num(g[0] * 1e3, 0), fmt_num(passos / g[1] / 1e9, 1),
                       fmt_num(g[2], 4)]
                      + ["--" if v is None else f"$\\approx${v:.0f}" for v in cz.values()])
        csv.append({"versao": nome, "custo_fixo_s": g[0], "b_s_por_N2": g[1],
                    "vazao_interacoes_por_s": passos / g[1],
                    "r2": g[2], **{f"cruzamento_{k}": v for k, v in cz.items()}})
    salvar_tabela(pd.DataFrame(csv), pasta, "tab7_cuda_custo_fixo",
                  latex_tabela(["Versão", "$a$ (ms)", "Vazão (G int./s)", "$R^2$"]
                               + [f"$N^*$ vs. {k}" for k in cpu], linhas,
                               "lrrr" + "r" * len(cpu),
                               f"Ajuste $T(N) = a + bN^2$ da GPU ({passos} passos) e "
                               "tamanho $N^*$ a partir do qual a GPU supera a CPU. "
                               "Vazão $=$ passos$/b$ (interações calculadas por segundo, "
                               "descontado o custo fixo).",
                               "tab:cuda"))

    # Estatisticas completas (apendice / conferencia)
    st.sort_values(["tecnica", "otimizada", "workers", "N"]).to_csv(
        pasta / "estatisticas_completas.csv", index=False)
    print("  tabela: estatisticas_completas.csv")


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", "-i", nargs="+", required=True,
                    help="CSV(s) brutos do benchmark (o ultimo tem prioridade).")
    ap.add_argument("--output", "-o", default="results/artigo")
    ap.add_argument("--callgrind", default="results/profiling/callgrind")
    ap.add_argument("--workers", type=int, default=8,
                    help="Workers usados para OpenMP/MPI nas figuras principais.")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--n-escala", type=int, nargs="+", default=[1000, 5000, 10000],
                    help="Valores de N nas curvas de escalabilidade.")
    ap.add_argument("--nucleos", type=int, default=6,
                    help="Nucleos fisicos da CPU (marcados na escalabilidade; 0 omite).")
    ap.add_argument("--escala-original", action="store_true",
                    help="Usa as versoes ORIGINAIS de OpenMP/MPI na fig3/tab6.")
    ap.add_argument("--cg-n", type=int, default=500)
    ap.add_argument("--cg-passos", type=int, default=10)
    a = ap.parse_args()

    df = carregar(a.input, a.steps)
    passos = int(df["steps"].iloc[0])
    st = estatisticas(df)
    pr = principais(st, a.workers)

    out = Path(a.output)
    pf, pt = out / "figuras", out / "tabelas"
    pf.mkdir(parents=True, exist_ok=True)
    pt.mkdir(parents=True, exist_ok=True)

    print("Origem das medicoes por versao:")
    print(df.groupby("version")["arquivo"].unique().to_string())

    print("Figuras:")
    fig_tempo(pr, pf, a.workers)
    fig_speedup(pr, pf, a.workers)
    nucleos = a.nucleos or None
    otim_escala = not a.escala_original
    fig_escalabilidade(st, pf, a.n_escala, nucleos, otim_escala)
    fig_boxplot(df, pf, a.workers)
    fig_otimizacoes(st, pf, a.workers, max(pr["N"]))
    fig_cuda_custo_fixo(pr, pf)
    cg = ler_callgrind(Path(a.callgrind))
    if not cg.empty:
        fig_callgrind(cg, pf, a.cg_n, a.cg_passos)
        cg = cg[(cg["N"] == a.cg_n) & (cg["passos"] == a.cg_passos)]

    print("Tabelas:")
    tabelas(st, pr, cg, pt, a.workers, a.n_escala, passos, nucleos, otim_escala)


if __name__ == "__main__":
    main()
