
#!/bin/bash

set -euo pipefail

# Diretorio principal do projeto
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Configuracoes experimentais
REPS="${REPS:-30}"
STEPS="${STEPS:-100}"
SIZES="${SIZES:-100 500 1000 2000}"

# Executavel
BIN="$ROOT_DIR/sequential"

# Identificacao da execucao
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT="$ROOT_DIR/results/raw/benchmark_${TIMESTAMP}.csv"

mkdir -p "$ROOT_DIR/results/raw"

# Compilacao
echo "Compilando versao sequencial..."
make -C "$ROOT_DIR" clean
make -C "$ROOT_DIR"

# Cabecalho CSV
echo "N,steps,rep,time_seconds,timestamp" > "$OUTPUT"

echo "Iniciando benchmark..."
echo "Repeticoes: $REPS"
echo "Passos: $STEPS"
echo "Particulas: $SIZES"

for N in $SIZES; do

    echo ""
    echo "Testando N=$N"

    for ((r=1; r<=REPS; r++)); do

        ELAPSED=$("$BIN" "$N" "$STEPS")
        EXEC_TIME=$(date --iso-8601=seconds)

        echo "$N,$STEPS,$r,$ELAPSED,$EXEC_TIME" >> "$OUTPUT"

        echo "Execucao $r/$REPS: ${ELAPSED}s"

    done

done

echo ""
echo "Benchmark finalizado!"
echo "Resultados salvos em: $OUTPUT"
