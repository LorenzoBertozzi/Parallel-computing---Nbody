#!/bin/bash

set -euo pipefail

# ============================================================
# CONFIGURACOES
# ============================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

N="${N:-500}"
STEPS="${STEPS:-10}"

PROFILE_DIR="$ROOT_DIR/results/profiling/callgrind"
BUILD_DIR="$ROOT_DIR/results/bin/profile"

mkdir -p "$PROFILE_DIR" "$BUILD_DIR"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# ============================================================
# VERIFICACAO DAS FERRAMENTAS
# ============================================================

echo "=========================================="
echo " VERIFICANDO FERRAMENTAS"
echo "=========================================="

for TOOL in gcc mpicc mpirun valgrind callgrind_annotate; do
    if ! command -v "$TOOL" >/dev/null 2>&1; then
        echo "ERRO: ferramenta nao encontrada: $TOOL" >&2
        exit 1
    fi
done

# ============================================================
# COMPILACAO PARA PROFILING
# ============================================================

echo ""
echo "=========================================="
echo " COMPILANDO VERSOES PARA PROFILING"
echo "=========================================="

echo "[1/6] Sequencial original..."

gcc -Wall -O2 -g \
    -o "$BUILD_DIR/sequential" \
    "$ROOT_DIR/sequential.c" \
    "$ROOT_DIR/generate.c" \
    -lm

echo "[2/6] Sequencial otimizada..."

gcc -Wall -O2 -g \
    -o "$BUILD_DIR/optimized" \
    "$ROOT_DIR/optimized/optimized.c" \
    "$ROOT_DIR/optimized/generate.c" \
    -lm

echo "[3/6] OpenMP original..."

gcc -Wall -O2 -g -fopenmp \
    -o "$BUILD_DIR/openmp" \
    "$ROOT_DIR/openmp/openMP.c" \
    "$ROOT_DIR/openmp/generate.c" \
    -lm

echo "[4/6] OpenMP otimizada..."

gcc -Wall -O2 -g -fopenmp \
    -o "$BUILD_DIR/openmp_optimized" \
    "$ROOT_DIR/openmp-optimized/openMP.c" \
    "$ROOT_DIR/openmp-optimized/generate.c" \
    -lm

echo "[5/6] MPI original..."

mpicc -Wall -O2 -g \
    -o "$BUILD_DIR/mpi" \
    "$ROOT_DIR/MPI/mpi.c" \
    "$ROOT_DIR/MPI/generate.c" \
    -lm

echo "[6/6] MPI otimizada..."

mpicc -Wall -O2 -g \
    -o "$BUILD_DIR/mpi_optimized" \
    "$ROOT_DIR/MPI-optimized/mpi-optimized.c" \
    "$ROOT_DIR/MPI-optimized/generate.c" \
    -lm

# ============================================================
# FUNCAO DE PROFILING
# ============================================================

profile_variant() {

    local VERSION="$1"
    local PARALLELISM="$2"
    local BIN="$3"

    local OUT_FILE
    local TXT_FILE

    OUT_FILE="$PROFILE_DIR/callgrind_${VERSION}_N${N}_S${STEPS}_${TIMESTAMP}.out"
    TXT_FILE="$PROFILE_DIR/callgrind_${VERSION}_N${N}_S${STEPS}_${TIMESTAMP}.txt"

    echo ""
    echo "------------------------------------------"
    echo "Profiling: $VERSION"
    echo "Particulas: $N"
    echo "Passos: $STEPS"
    echo "------------------------------------------"

    if [[ "$PARALLELISM" == "openmp" ]]; then

        OMP_NUM_THREADS=1 \
        OMP_DYNAMIC=FALSE \
        valgrind \
            --tool=callgrind \
            --callgrind-out-file="$OUT_FILE" \
            --dump-instr=yes \
            --collect-jumps=yes \
            "$BIN" "$N" "$STEPS"

    elif [[ "$PARALLELISM" == "mpi" ]]; then

        mpirun --oversubscribe -np 1 \
            valgrind \
                --tool=callgrind \
                --callgrind-out-file="$OUT_FILE" \
                --dump-instr=yes \
                --collect-jumps=yes \
                "$BIN" "$N" "$STEPS"

    else

        valgrind \
            --tool=callgrind \
            --callgrind-out-file="$OUT_FILE" \
            --dump-instr=yes \
            --collect-jumps=yes \
            "$BIN" "$N" "$STEPS"

    fi

    echo ""
    echo "Gerando relatorio..."

    callgrind_annotate \
        --inclusive=yes \
        --threshold=1 \
        "$OUT_FILE" > "$TXT_FILE"

    echo "Arquivo bruto: $OUT_FILE"
    echo "Relatorio: $TXT_FILE"
}

# ============================================================
# EXECUCAO DO PROFILING
# ============================================================

echo ""
echo "=========================================="
echo " INICIANDO CALLGRIND"
echo "=========================================="

echo "Particulas: $N"
echo "Passos: $STEPS"

# Sequencial original
profile_variant \
    "sequential" "sequential" \
    "$BUILD_DIR/sequential"

# Sequencial otimizada
profile_variant \
    "optimized" "sequential" \
    "$BUILD_DIR/optimized"

# OpenMP original - uma thread
profile_variant \
    "openmp" "openmp" \
    "$BUILD_DIR/openmp"

# OpenMP otimizada - uma thread
profile_variant \
    "openmp_optimized" "openmp" \
    "$BUILD_DIR/openmp_optimized"

# MPI original - um processo
profile_variant \
    "mpi" "mpi" \
    "$BUILD_DIR/mpi"

# MPI otimizada - um processo
profile_variant \
    "mpi_optimized" "mpi" \
    "$BUILD_DIR/mpi_optimized"

# ============================================================
# FINALIZACAO
# ============================================================

echo ""
echo "=========================================="
echo " CALLGRIND FINALIZADO!"
echo "=========================================="

echo "Resultados salvos em:"
echo "$PROFILE_DIR"