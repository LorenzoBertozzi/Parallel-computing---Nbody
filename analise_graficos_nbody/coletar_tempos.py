#!/usr/bin/env python3
"""Coleta tempos de parede da versão normal ou instrumentada por Callgrind."""
import argparse
import csv
import shutil
import subprocess
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
OUT = SCRIPT_DIR / "dados" / "tempos_execucao.csv"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sequencial", "callgrind"], required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--executable", default="./sequential_prof")
    ap.add_argument("--output", default=str(OUT))
    args = ap.parse_args()

    exe = Path(args.executable)
    if not exe.is_absolute():
        exe = (Path.cwd() / exe).resolve()
    if not exe.exists():
        raise SystemExit(f"Executável não encontrado: {exe}")

    valgrind = shutil.which("valgrind")
    if args.mode == "callgrind" and not valgrind:
        raise SystemExit("Valgrind não encontrado no PATH.")

    out = Path(args.output)
    if not out.is_absolute():
        out = (Path.cwd() / out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    exists = out.exists() and out.stat().st_size > 0

    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "n", "steps", "rep", "time_seconds"])
        if not exists:
            writer.writeheader()
        for rep in range(1, args.reps + 1):
            command = [str(exe), str(args.n), str(args.steps)]
            if args.mode == "callgrind":
                command = [valgrind, "--tool=callgrind", "--cache-sim=yes",
                           "--branch-sim=yes", "--quiet"] + command
            start = time.perf_counter()
            proc = subprocess.run(command, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.PIPE, text=True)
            elapsed = time.perf_counter() - start
            if proc.returncode != 0:
                raise SystemExit(
                    f"Falha na repetição {rep}: {proc.stderr[-2000:]}"
                )
            writer.writerow({
                "mode": args.mode, "n": args.n, "steps": args.steps,
                "rep": rep, "time_seconds": f"{elapsed:.9f}"
            })
            f.flush()
            print(f"{args.mode}: N={args.n}, passos={args.steps}, "
                  f"repetição={rep}/{args.reps}, tempo={elapsed:.6f} s")
    print(f"\nDados adicionados em: {out}")

if __name__ == "__main__":
    main()
