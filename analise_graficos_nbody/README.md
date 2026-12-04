# Análise gráfica do projeto N-body

Esta pasta reúne scripts e dados para gerar gráficos comparando o benchmark sequencial
com a execução instrumentada pelo Callgrind.

## Estrutura

- `coletar_tempos.py`: mede repetidamente o tempo de execução normal ou com Valgrind/Callgrind.
- `gerar_graficos.py`: gera os gráficos a partir dos CSVs.
- `dados/benchmark_resumo.csv`: estatísticas já conhecidas do benchmark sequencial (N=100, 500, 1000 e 2000; 100 passos; 30 repetições).
- `dados/callgrind_regioes.csv`: regiões de código identificadas no relatório Callgrind (N=500, 10 passos).
- `dados/callgrind_eventos.csv`: contadores simulados reportados pelo Callgrind.
- `dados/tempos_execucao.csv`: arquivo inicialmente vazio, preenchido pelo coletor.
- `graficos/`: destino dos PNGs e SVGs.

## Requisitos

No Linux, com Python 3:

```bash
python3 -m pip install --user pandas matplotlib numpy
```

Se a instalação via pip for bloqueada pela distribuição, use o ambiente virtual:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas matplotlib numpy
```

## Como usar

Coloque esta pasta dentro da raiz do projeto `Parallel-computing---Nbody`, ao lado de
`sequential_prof` e da pasta `profiling/`.

### 1. Coletar 30 tempos da versão normal para N=500, S=10

```bash
python3 analise_graficos/coletar_tempos.py --mode sequencial --n 500 --steps 10 --reps 30
```

### 2. (Opcional) Medir o tempo de parede com Valgrind/Callgrind

```bash
python3 analise_graficos/coletar_tempos.py --mode callgrind --n 500 --steps 10 --reps 3
```

Isto mede o tempo de parede de uma execução instrumentada. **Não é tempo de execução
equivalente ao tempo normal**: o Valgrind introduz uma sobrecarga muito grande. Use-o
apenas para ilustrar o custo da instrumentação, nunca para afirmar que o algoritmo ficou
mais lento em condições normais.

O comando `callgrind` pressupõe que `valgrind` esteja instalado e acessível no PATH.

### 3. Gerar todos os gráficos

```bash
python3 analise_graficos/gerar_graficos.py
```

Os gráficos serão salvos em `analise_graficos/graficos/`, em PNG (300 dpi) e SVG.

## Gráficos produzidos

1. `01_escalabilidade_sequencial`: dispersão/curva do tempo médio por tamanho N, com barras
   de desvio-padrão e curva de referência quadrática normalizada.
2. `02_boxplot_tempos`: boxplot dos tempos individuais do benchmark. É gerado quando existem
   pelo menos duas medições individuais por configuração no CSV `tempos_execucao.csv`.
3. `03_comparacao_sequencial_callgrind`: comparação dos tempos de parede normal e instrumentado
   para entradas coincidentes, se houver medições dos dois modos.
4. `04_hotspots_callgrind`: distribuição de instruções das principais regiões anotadas.
5. `05_cache_misses_callgrind`: eventos simulados de cache.
6. `06_desvios_callgrind`: desvios condicionais/indiretos e respectivas previsões incorretas.

## Interpretação metodológica importante

- O benchmark sequencial mede tempo de parede em segundos.
- `Ir` do Callgrind é uma contagem de instruções executadas, não segundos nem ciclos de CPU.
- Os percentuais das regiões do gráfico de hotspots são custos próprios (self cost) anotados
  em linhas/regiões distintas, e não custos inclusivos de funções. Assim evitamos somar
  percentuais hierárquicos sobrepostos.
- `compute_accelerations()` tem custo inclusivo de 99,85% e `main()` de 99,96%; esses valores
  são apresentados no texto/tabela do relatório, não somados no gráfico de regiões.
- Callgrind simula eventos de cache e branch; não são contadores físicos do processador.
- O benchmark histórico de 100 passos e o Callgrind N=500/S=10 têm cargas diferentes.
  O coletor permite obter uma medição normal N=500/S=10 para uma comparação com a mesma
  entrada.
- Os dados históricos de benchmark disponíveis aqui são estatísticas resumidas. O boxplot
  histórico exige o CSV bruto com cada repetição; não se devem fabricar amostras a partir
  de média/desvio-padrão.
