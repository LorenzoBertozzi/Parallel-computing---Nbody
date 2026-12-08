
#include "generate.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>
#include <time.h>

#define ETA 0.05
#define EPSILON 0.001
#define SEED 42

// Estrutura auxiliar para armazenar as aceleracoes.
typedef struct {
    float ax, ay, az;
} Acceleration;


// Calcula as aceleracoes distribuindo as particulas entre os processos.
void compute_accelerations_mpi(
    Particle *p,
    unsigned int N,
    float *max_a,
    float epsilon,
    int rank,
    int *counts,
    int *displs,
    MPI_Datatype MPI_ACCEL,
    Acceleration *local_acc,
    Acceleration *all_acc
) {
    int local_n = counts[rank];
    int start = displs[rank];

    float epsilon_squared = epsilon * epsilon;
    float max_a_local = -1.0f;

    // Cada processo calcula as aceleracoes de sua parte das particulas.
    for (int k = 0; k < local_n; k++) {

        unsigned int i = (unsigned int)(start + k);

        float ax = 0.0f;
        float ay = 0.0f;
        float az = 0.0f;

        for (unsigned int j = 0; j < N; j++) {

            if (i != j) {

                float rx = p[i].x - p[j].x;
                float ry = p[i].y - p[j].y;
                float rz = p[i].z - p[j].z;

                float r_squared =
                    rx * rx + ry * ry + rz * rz;

                //float coef = p[j].mass /
                    // pow(r_squared + epsilon_squared, 1.5);
                //optmized
                float d2 = r_squared + epsilon_squared;
                float coef = p[j].mass / (d2 * sqrt(d2)); // m / d2^1.5

                ax -= coef * rx;
                ay -= coef * ry;
                az -= coef * rz;
            }
        }

        local_acc[k].ax = ax;
        local_acc[k].ay = ay;
        local_acc[k].az = az;

        float a = ax * ax + ay * ay + az * az;

        if (a > max_a_local)
            max_a_local = a;
    }

    // Reune as aceleracoes calculadas por todos os processos.
    MPI_Allgatherv(
        local_acc,
        local_n,
        MPI_ACCEL,
        all_acc,
        counts,
        displs,
        MPI_ACCEL,
        MPI_COMM_WORLD
    );

    // Cada processo atualiza o vetor completo de aceleracoes.
    for (unsigned int i = 0; i < N; i++) {
        p[i].ax = all_acc[i].ax;
        p[i].ay = all_acc[i].ay;
        p[i].az = all_acc[i].az;
    }

    // Encontra a maior aceleracao entre todos os processos.
    float max_a_global;

    MPI_Allreduce(
        &max_a_local,
        &max_a_global,
        1,
        MPI_FLOAT,
        MPI_MAX,
        MPI_COMM_WORLD
    );

    *max_a = sqrt(max_a_global);
}


int main(int argc, char **argv) {

    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Validacao dos argumentos.
    if (argc != 3 && argc != 4) {

        if (rank == 0) {
            fprintf(stderr,
                "Use: %s <num. of particles> <num. of steps> [-p]\n",
                argv[0]);
        }

        MPI_Finalize();
        return 1;
    }

    int arg1 = atoi(argv[1]);
    int arg2 = atoi(argv[2]);

    if (arg1 <= 0 || arg2 <= 0) {

        if (rank == 0) {
            fprintf(stderr,
                "Use: %s <num. of particles> <num. of steps> [-p]\n",
                argv[0]);
        }

        MPI_Finalize();
        return 1;
    }

    if (argc == 4 && strcmp(argv[3], "-p") != 0) {

        if (rank == 0) {
            fprintf(stderr,
                "Use: %s <num. of particles> <num. of steps> [-p]\n",
                argv[0]);
        }

        MPI_Finalize();
        return 1;
    }

    unsigned int N = (unsigned int)arg1;
    unsigned int N_steps = (unsigned int)arg2;

    int print_positions =
        (argc == 4 && strcmp(argv[3], "-p") == 0);

    float dt, dt_old, eta, epsilon, max_a;

    eta = ETA;
    epsilon = EPSILON;

    // Alocacao das particulas.
    Particle *p;

    if (rank == 0) {
        p = generate_bodies(N, SEED);
    } else {
        p = malloc(N * sizeof(Particle));
    }

    if (p == NULL) {
        fprintf(stderr, "Process %d: memory allocation error.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Distribui o estado inicial para todos os processos.
    MPI_Bcast(
        p,
        (int)(N * sizeof(Particle)),
        MPI_BYTE,
        0,
        MPI_COMM_WORLD
    );

    // Divide as particulas entre os processos.
    int *counts = malloc(size * sizeof(int));
    int *displs = malloc(size * sizeof(int));

    if (counts == NULL || displs == NULL) {
        fprintf(stderr, "Process %d: memory allocation error.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int base = (int)N / size;
    int remainder = (int)N % size;

    for (int r = 0; r < size; r++) {

        counts[r] = base + (r < remainder ? 1 : 0);

        displs[r] = (r == 0)
            ? 0
            : displs[r - 1] + counts[r - 1];
    }

    // Cria o tipo MPI para a estrutura Acceleration.
    MPI_Datatype MPI_ACCEL;

    MPI_Type_contiguous(3, MPI_FLOAT, &MPI_ACCEL);
    MPI_Type_commit(&MPI_ACCEL);

    // Buffers de aceleracao de cada processo.
    int local_n = counts[rank];

    Acceleration *local_acc =
        malloc((local_n > 0 ? local_n : 1) * sizeof(Acceleration));

    Acceleration *all_acc =
        malloc(N * sizeof(Acceleration));

    if (local_acc == NULL || all_acc == NULL) {
        fprintf(stderr, "Process %d: memory allocation error.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Sincroniza os processos antes de iniciar a medicao.
    MPI_Barrier(MPI_COMM_WORLD);

    struct timespec start, finish;
    double elapsed;

    if (rank == 0)
        clock_gettime(CLOCK_MONOTONIC, &start);

    // Primeiro passo: utiliza as velocidades iniciais.
    compute_accelerations_mpi(
        p, N, &max_a, epsilon,
        rank, counts, displs, MPI_ACCEL,
        local_acc, all_acc
    );

    dt = sqrt(eta * epsilon / max_a);

    for (unsigned int i = 0; i < N; i++) {

        p[i].x_old = p[i].x;
        p[i].y_old = p[i].y;
        p[i].z_old = p[i].z;

        p[i].x = p[i].x_old +
                 p[i].vx * dt +
                 0.5 * p[i].ax * dt * dt;

        p[i].y = p[i].y_old +
                 p[i].vy * dt +
                 0.5 * p[i].ay * dt * dt;

        p[i].z = p[i].z_old +
                 p[i].vz * dt +
                 0.5 * p[i].az * dt * dt;
    }

    dt_old = dt;

    // Demais passos da simulacao.
    for (unsigned int step = 1; step < N_steps; step++) {

        compute_accelerations_mpi(
            p, N, &max_a, epsilon,
            rank, counts, displs, MPI_ACCEL,
            local_acc, all_acc
        );

        dt = sqrt(eta * epsilon / max_a);

        for (unsigned int i = 0; i < N; i++) {

            float new_x =
                p[i].x +
                (p[i].x - p[i].x_old) * (dt / dt_old) +
                p[i].ax * dt * (dt + dt_old) / 2.0;

            float new_y =
                p[i].y +
                (p[i].y - p[i].y_old) * (dt / dt_old) +
                p[i].ay * dt * (dt + dt_old) / 2.0;

            float new_z =
                p[i].z +
                (p[i].z - p[i].z_old) * (dt / dt_old) +
                p[i].az * dt * (dt + dt_old) / 2.0;

            p[i].x_old = p[i].x;
            p[i].y_old = p[i].y;
            p[i].z_old = p[i].z;

            p[i].x = new_x;
            p[i].y = new_y;
            p[i].z = new_z;
        }

        dt_old = dt;
    }

    // Garante que todos terminaram antes de encerrar a medicao.
    MPI_Barrier(MPI_COMM_WORLD);

    if (rank == 0)
        clock_gettime(CLOCK_MONOTONIC, &finish);

    // Calcula o tempo decorrido no processo principal.
    if (rank == 0) {

        elapsed = (double)(finish.tv_sec - start.tv_sec);

        elapsed +=
            (double)(finish.tv_nsec - start.tv_nsec) * 1e-9;

        printf("%.9f\n", elapsed);

        // Imprime as posicoes finais somente no processo principal.
        if (print_positions) {

            for (unsigned int i = 0; i < N; i++) {
                printf("%.6f,%.6f,%.6f\n",
                    p[i].x, p[i].y, p[i].z);
            }
        }
    }

    // Libera a memoria.
    free(p);
    free(counts);
    free(displs);
    free(local_acc);
    free(all_acc);

    MPI_Type_free(&MPI_ACCEL);

    MPI_Finalize();

    return 0;
}
