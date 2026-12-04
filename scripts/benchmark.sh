
#!/bin/bash

set -euo pipefail

# ============================================================
# CONFIGURACOES
# ============================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

REPS="${REPS:-30}"
STEPS="${STEPS:-100}"
SIZES="${SIZES:-100 500 1000 2000 5000 10000}"

THREADS="${THREADS:-1 2 4 8}"
PROCESSES="${PROCESSES:-1 2 4 8}"

WARMUPS="${WARMUPS:-1}"

# Diretorios de resultados
BUILD_DIR="$ROOT_DIR/results/bin"
RAW_DIR="$ROOT_DIR/results/raw"

mkdir -p "$BUILD_DIR" "$RAW_DIR"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT="$RAW_DIR/benchmark_${TIMESTAMP}.csv"

# ============================================================
# COMPILACAO
# ============================================================

echo "=========================================="
echo " COMPILANDO IMPLEMENTACOES"
echo "=========================================="

echo "[1/6] Sequencial original..."
gcc -Wall -O2 \
    -o "$BUILD_DIR/sequential" \
    "$ROOT_DIR/sequential.c" \
    "$ROOT_DIR/generate.c" \
    -lm

echo "[2/6] Sequencial otimizada..."
gcc -Wall -O2 \
    -o "$BUILD_DIR/optimized" \
    "$ROOT_DIR/optimized/optimized.c" \
    "$ROOT_DIR/optimized/generate.c" \
    -lm

echo "[3/6] OpenMP..."
gcc -Wall -O2 -fopenmp \
    -o "$BUILD_DIR/openmp" \
    "$ROOT_DIR/openmp/openMP.c" \
    "$ROOT_DIR/openmp/generate.c" \
    -lm

echo "[4/6] OpenMP otimizado..."
gcc -Wall -O2 -fopenmp \
    -o "$BUILD_DIR/openmp_optimized" \
    "$ROOT_DIR/openmp-optimized/openMP.c" \
    "$ROOT_DIR/openmp-optimized/generate.c" \
    -lm

echo "[5/6] MPI..."
mpicc -Wall -O2 \
    -o "$BUILD_DIR/mpi" \
    "$ROOT_DIR/MPI/mpi.c" \
    "$ROOT_DIR/MPI/generate.c" \
    -lm

echo "[6/6] MPI otimizado..."
mpicc -Wall -O2 \
    -o "$BUILD_DIR/mpi_optimized" \
    "$ROOT_DIR/MPI-optimized/mpi-optimized.c" \
    "$ROOT_DIR/MPI-optimized/generate.c" \
    -lm

echo ""
echo "Todas as implementacoes foram compiladas!"
echo ""

# ============================================================
# CSV
# ============================================================

echo "version,parallelism,workers,N,steps,rep,time_seconds,timestamp" > "$OUTPUT"

# ============================================================
# FUNCAO DE REGISTRO
# ============================================================

run_case() {

    local VERSION="$1"
    local PARALLELISM="$2"
    local WORKERS="$3"
    local N="$4"
    local REP="$5"
    local BIN="$6"

    local ELAPSED

    if [[ "$PARALLELISM" == "openmp" ]]; then

        ELAPSED=$(
            OMP_NUM_THREADS="$WORKERS" \
            OMP_DYNAMIC=FALSE \
            "$BIN" "$N" "$STEPS"
        )

    elif [[ "$PARALLELISM" == "mpi" ]]; then

        ELAPSED=$(
            mpirun --oversubscribe -np "$WORKERS" \
            "$BIN" "$N" "$STEPS"
        )

    else

        ELAPSED=$("$BIN" "$N" "$STEPS")

    fi

    # Extrai a ultima linha da saida do programa.
    ELAPSED=$(echo "$ELAPSED" | tail -n 1)

    # Verifica se o resultado e numerico.
    if ! [[ "$ELAPSED" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        echo "ERRO: tempo invalido em $VERSION: $ELAPSED" >&2
        exit 1
    fi

    local EXEC_TIME
    EXEC_TIME=$(date --iso-8601=seconds)

    echo "$VERSION,$PARALLELISM,$WORKERS,$N,$STEPS,$REP,$ELAPSED,$EXEC_TIME" \
        >> "$OUTPUT"

    echo "$VERSION | N=$N | workers=$WORKERS | rep=$REP/$REPS | ${ELAPSED}s"
}

# ============================================================
# FUNCAO DE REPETICAO
# ============================================================

benchmark_variant() {

    local VERSION="$1"
    local PARALLELISM="$2"
    local WORKERS="$3"
    local BIN="$4"
    local N="$5"

    echo ""
    echo "------------------------------------------"
    echo "Versao: $VERSION"
    echo "Paralelismo: $PARALLELISM"
    echo "Workers: $WORKERS"
    echo "Particulas: $N"
    echo "------------------------------------------"

    # Execucoes de aquecimento (nao registradas).
    for ((w=1; w<=WARMUPS; w++)); do

        echo "Aquecimento $w/$WARMUPS"

        if [[ "$PARALLELISM" == "openmp" ]]; then

            OMP_NUM_THREADS="$WORKERS" \
            OMP_DYNAMIC=FALSE \
            "$BIN" "$N" "$STEPS" > /dev/null

        elif [[ "$PARALLELISM" == "mpi" ]]; then

            mpirun --oversubscribe -np "$WORKERS" \
                "$BIN" "$N" "$STEPS" > /dev/null

        else

            "$BIN" "$N" "$STEPS" > /dev/null

        fi
    done

    # Repeticoes registradas.
    for ((r=1; r<=REPS; r++)); do
        run_case "$VERSION" "$PARALLELISM" "$WORKERS" \
            "$N" "$r" "$BIN"
    done
}

# ============================================================
# BENCHMARK
# ============================================================

echo "=========================================="
echo " INICIANDO BENCHMARK"
echo "=========================================="

echo "Repeticoes: $REPS"
echo "Passos: $STEPS"
echo "Particulas: $SIZES"
echo "Threads: $THREADS"
echo "Processos: $PROCESSES"
echo "Aquecimentos: $WARMUPS"
echo ""

for N in $SIZES; do

    echo ""
    echo "##########################################"
    echo " TESTANDO N=$N"
    echo "##########################################"

    # --------------------------------------------------------
    # SEQUENCIAL ORIGINAL
    # --------------------------------------------------------

    benchmark_variant \
        "sequential" "sequential" 1 \
        "$BUILD_DIR/sequential" "$N"

    # --------------------------------------------------------
    # SEQUENCIAL OTIMIZADA
    # --------------------------------------------------------

    benchmark_variant \
        "optimized" "sequential" 1 \
        "$BUILD_DIR/optimized" "$N"

    # --------------------------------------------------------
    # OPENMP ORIGINAL
    # --------------------------------------------------------

    for T in $THREADS; do

        benchmark_variant \
            "openmp" "openmp" "$T" \
            "$BUILD_DIR/openmp" "$N"

    done

    # --------------------------------------------------------
    # OPENMP OTIMIZADO
    # --------------------------------------------------------

    for T in $THREADS; do

        benchmark_variant \
            "openmp_optimized" "openmp" "$T" \
            "$BUILD_DIR/openmp_optimized" "$N"

    done

    # --------------------------------------------------------
    # MPI ORIGINAL
    # --------------------------------------------------------

    for P in $PROCESSES; do

        benchmark_variant \
            "mpi" "mpi" "$P" \
            "$BUILD_DIR/mpi" "$N"

    done

    # --------------------------------------------------------
    # MPI OTIMIZADO
    # --------------------------------------------------------

    for P in $PROCESSES; do

        benchmark_variant \
            "mpi_optimized" "mpi" "$P" \
            "$BUILD_DIR/mpi_optimized" "$N"

    done

done

# ============================================================
# FINALIZACAO
# ============================================================

echo ""
echo "=========================================="
echo " BENCHMARK FINALIZADO!"
echo "=========================================="

echo "Resultados salvos em:"
echo "$OUTPUT"
