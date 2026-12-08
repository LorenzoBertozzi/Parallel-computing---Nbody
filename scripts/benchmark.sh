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

# Versoes a executar (permite rodar so um subconjunto, ex.:
#   VERSIONS="optimized openmp_optimized mpi_optimized" ./scripts/benchmark.sh)
VERSIONS="${VERSIONS:-sequential optimized openmp openmp_optimized mpi mpi_optimized cuda cuda_optimized}"

CUDA_ARCH="${CUDA_ARCH:-sm_120}"

# Diretorios
BUILD_DIR="$ROOT_DIR/results/bin"
RAW_DIR="$ROOT_DIR/results/raw"

mkdir -p "$BUILD_DIR" "$RAW_DIR"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT="$RAW_DIR/benchmark_${TIMESTAMP}.csv"

# ============================================================
# VERIFICACAO DAS FERRAMENTAS
# ============================================================

echo "=========================================="
echo " VERIFICANDO FERRAMENTAS"
echo "=========================================="

for TOOL in gcc mpicc mpirun nvcc; do
    if ! command -v "$TOOL" >/dev/null 2>&1; then
        echo "ERRO: ferramenta nao encontrada: $TOOL" >&2
        exit 1
    fi
done

echo "GCC:  $(gcc --version | head -n 1)"
echo "MPI:  $(mpicc --version | head -n 1)"
echo "NVCC: $(nvcc --version | tail -n 1)"
echo ""

# ============================================================
# COMPILACAO
# ============================================================

echo "=========================================="
echo " COMPILANDO IMPLEMENTACOES"
echo "=========================================="

echo "[1/8] Sequencial original..."

gcc -Wall -O2 \
    -o "$BUILD_DIR/sequential" \
    "$ROOT_DIR/sequential.c" \
    "$ROOT_DIR/generate.c" \
    -lm

echo "[2/8] Sequencial otimizada..."

gcc -Wall -O2 \
    -o "$BUILD_DIR/optimized" \
    "$ROOT_DIR/optimized/optimized.c" \
    "$ROOT_DIR/optimized/generate.c" \
    -lm

echo "[3/8] OpenMP original..."

gcc -Wall -O2 -fopenmp \
    -o "$BUILD_DIR/openmp" \
    "$ROOT_DIR/openmp/openMP.c" \
    "$ROOT_DIR/openmp/generate.c" \
    -lm

echo "[4/8] OpenMP otimizada..."

gcc -Wall -O2 -fopenmp \
    -o "$BUILD_DIR/openmp_optimized" \
    "$ROOT_DIR/openmp-optimized/openMP.c" \
    "$ROOT_DIR/openmp-optimized/generate.c" \
    -lm

echo "[5/8] MPI original..."

mpicc -Wall -O2 \
    -o "$BUILD_DIR/mpi" \
    "$ROOT_DIR/MPI/mpi.c" \
    "$ROOT_DIR/MPI/generate.c" \
    -lm

echo "[6/8] MPI otimizada..."

mpicc -Wall -O2 \
    -o "$BUILD_DIR/mpi_optimized" \
    "$ROOT_DIR/MPI-optimized/mpi-optimized.c" \
    "$ROOT_DIR/MPI-optimized/generate.c" \
    -lm

echo "[7/8] CUDA original..."

nvcc -O2 -arch="$CUDA_ARCH" \
    "$ROOT_DIR/CUDA/cuda.cu" \
    "$ROOT_DIR/CUDA/generate.c" \
    -o "$BUILD_DIR/cuda" \
    -lm

echo "[8/8] CUDA otimizada..."

nvcc -O2 -arch="$CUDA_ARCH" \
    "$ROOT_DIR/CUDA-optimized/cuda_optimized.cu" \
    "$ROOT_DIR/CUDA-optimized/generate.c" \
    -o "$BUILD_DIR/cuda_optimized" \
    -lm

echo ""
echo "Todas as oito implementacoes foram compiladas!"
echo ""

# ============================================================
# CSV
# ============================================================

echo "version,parallelism,workers,N,steps,rep,time_seconds,timestamp" \
    > "$OUTPUT"

# ============================================================
# EXECUCAO DE UMA IMPLEMENTACAO
# ============================================================

run_program() {

    local PARALLELISM="$1"
    local WORKERS="$2"
    local BIN="$3"
    local N="$4"

    if [[ "$PARALLELISM" == "openmp" ]]; then

        OMP_NUM_THREADS="$WORKERS" \
        OMP_DYNAMIC=FALSE \
        "$BIN" "$N" "$STEPS"

    elif [[ "$PARALLELISM" == "mpi" ]]; then

        mpirun --oversubscribe -np "$WORKERS" \
            "$BIN" "$N" "$STEPS"

    else

        "$BIN" "$N" "$STEPS"

    fi
}

# ============================================================
# REGISTRO DE UMA EXECUCAO
# ============================================================

run_case() {

    local VERSION="$1"
    local PARALLELISM="$2"
    local WORKERS="$3"
    local N="$4"
    local REP="$5"
    local BIN="$6"

    local RESULT
    local ELAPSED

    RESULT=$(run_program "$PARALLELISM" "$WORKERS" "$BIN" "$N")

    ELAPSED=$(echo "$RESULT" | tail -n 1)

    # Aceita numeros decimais e notacao cientifica
    if ! [[ "$ELAPSED" =~ ^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]]; then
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
# BENCHMARK DE UMA IMPLEMENTACAO
# ============================================================

benchmark_variant() {

    local VERSION="$1"
    local PARALLELISM="$2"
    local WORKERS="$3"
    local BIN="$4"
    local N="$5"

    if [[ " $VERSIONS " != *" $VERSION "* ]]; then
        return 0
    fi

    echo ""
    echo "------------------------------------------"
    echo "Versao: $VERSION"
    echo "Paralelismo: $PARALLELISM"
    echo "Workers: $WORKERS"
    echo "Particulas: $N"
    echo "------------------------------------------"

    # Aquecimento
    for ((w=1; w<=WARMUPS; w++)); do

        echo "Aquecimento $w/$WARMUPS"

        run_program "$PARALLELISM" "$WORKERS" "$BIN" "$N" \
            > /dev/null
    done

    # Repeticoes registradas
    for ((r=1; r<=REPS; r++)); do

        run_case "$VERSION" "$PARALLELISM" "$WORKERS" \
            "$N" "$r" "$BIN"

    done
}

# ============================================================
# INICIO DO BENCHMARK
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
echo "Versoes: $VERSIONS"
echo "Arquitetura CUDA: $CUDA_ARCH"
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
    # OPENMP OTIMIZADA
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
    # MPI OTIMIZADA
    # --------------------------------------------------------

    for P in $PROCESSES; do

        benchmark_variant \
            "mpi_optimized" "mpi" "$P" \
            "$BUILD_DIR/mpi_optimized" "$N"

    done

    # --------------------------------------------------------
    # CUDA ORIGINAL
    # --------------------------------------------------------

    benchmark_variant \
        "cuda" "cuda" 1 \
        "$BUILD_DIR/cuda" "$N"

    # --------------------------------------------------------
    # CUDA OTIMIZADA
    # --------------------------------------------------------

    benchmark_variant \
        "cuda_optimized" "cuda" 1 \
        "$BUILD_DIR/cuda_optimized" "$N"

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

echo ""
echo "Total de registros:"
tail -n +2 "$OUTPUT" | wc -l