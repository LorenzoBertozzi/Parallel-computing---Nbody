# Resultados

```text
results/
├── raw/                    CSVs brutos do benchmark (uma linha por execução)
├── profiling/callgrind/    saídas do Callgrind (.out) e relatórios anotados (.txt)
├── artigo/                 material do artigo (gerado — não editar à mão)
│   ├── figuras/            fig*.pdf (vetorial, para o LaTeX) e fig*.png (prévia)
│   └── tabelas/            tab*.tex (booktabs) e tab*.csv; estatisticas_completas.csv
├── analysis/               [legado] gráficos/tabelas antigos com as 8 versões
└── bin/                    binários compilados pelos scripts
```

## Conjunto de dados usado no artigo

| Arquivo | Conteúdo |
|---|---|
| `raw/benchmark_20261204_152332.csv` | 8 versões; N = 100, 500, 1000, 2000, 5000, 10000; 100 passos; 30 repetições; OpenMP/MPI com 1, 2, 4, 8 workers |
| `profiling/callgrind/*_N500_S10_20261207_101722.*` | Callgrind, N = 500, 10 passos, 1 thread/processo |

Os demais CSVs em `raw/` são execuções anteriores ou testes (sem CUDA, N=10, N=100000 com 2 repetições).

Hardware: Intel Core i5-12400F (6 núcleos / 12 threads), 16 GiB, NVIDIA GeForce RTX 5060 Ti (8 GiB).

## Escolhas de apresentação

- As figuras principais comparam **quatro versões otimizadas**: Sequencial, OpenMP (8 threads), MPI (8 processos) e CUDA.
- O **baseline** de speedup é a versão sequencial otimizada, ou seja, a melhor versão sequencial.
- O ganho de cada otimização (original → otimizada) aparece em uma figura e uma tabela próprias (fig5/tab4).
- O boxplot (fig4) mostra o **desvio relativo à mediana (%)** de cada configuração. Os tempos vão de milissegundos a dezenas de segundos, e em segundos as caixas colapsavam em linhas. Os pontos acima de +32% aparecem como ▲ na borda, com o valor máximo.

## Análises derivadas (calculadas a partir dos tempos)

- **Lei de Amdahl** (fig3 e tab6): ajusta T(p) = a + b/p só com p ≤ 6 (núcleos físicos), onde o modelo é válido; f = b/(a+b). A curva prevista é comparada com o speedup medido em 8 workers.
- **Karp-Flatt** (tab6): fração serial experimental e = (1/S − 1/p)/(1 − 1/p). Se `e` cresce com p, a perda vem de overhead ou de recurso de hardware, e não de código serial.
- **Custo fixo da GPU** (fig7 e tab7): ajusta T(N) = a + b·N². `a` é o custo fixo (contexto e cópias), a vazão é passos/b e N* é o tamanho a partir do qual a GPU supera a CPU.
- Com `--escala-original`, fig3 e tab6 usam as versões originais de OpenMP/MPI, que não foram afetadas pelo bug.

## Pendências antes da versão final

1. **Re-executar as versões otimizadas de CPU.** O código de `optimized`, `openmp_optimized` e `mpi_optimized` foi corrigido, então os dados atuais dessas três versões vêm do código antigo:
   - antes, o coeficiente era calculado como `m / d2 * sqrt(d2)` (= m/√d2) em vez de m/d2^1,5;
   - no MPI otimizado, uma chamada `pow(...)` solta ainda era executada a cada interação, e por isso o ganho era ≈1,0×.

   ```bash
   VERSIONS="optimized openmp_optimized mpi_optimized" ./scripts/benchmark.sh
   ```

2. **Re-executar o Callgrind** depois da correção (`./scripts/profile_callgrind.sh`).

3. **Regenerar as figuras e tabelas** combinando os CSVs. Quando a mesma configuração aparece em mais de um arquivo, valem as medições do último:

   ```bash
   python3 scripts/gerar_figuras_artigo.py \
       -i results/raw/benchmark_20261204_152332.csv results/raw/benchmark_<NOVO>.csv
   ```

Dependências: `pip install pandas matplotlib numpy`.
