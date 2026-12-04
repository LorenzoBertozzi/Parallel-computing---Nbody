# Parallel computing - Nbody

## 1. Caracterização do hardware

Componente	                            Especificação
_____________________________________________________________________
Processador	                            Intel Core i5-12400F
Arquitetura	                            x86_64
Núcleos                                 físicos	6
Threads                                 lógicas	12
Frequência máxima informada	            4,4 GHz
Memória RAM	                            16 GiB
Memória disponível no momento	        9,2 GiB
GPU	                                    NVIDIA GeForce RTX 5060 Ti
VRAM	                                8  GiB
Driver NVIDIA	                        595.99.02
Sistema operacional	                    Ubuntu 26.04 LTS
Kernel	                                7.0.0-38-generic
GCC	                                    15.2.0
_____________________________________________________________________

A)Executar o benchmark completo

./scripts/benchmark.sh

REPS=2 WARMUPS=1 STEPS=10 SIZES="100 500" THREADS="1 2" PROCESSES="1 2" ./scripts/benchmark.sh

B) Executar Callgrind

./scripts/profile_callgrind.sh

N=1000 STEPS=20 ./scripts/profile_callgrind.sh