#include "generate.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>

#define ETA 0.05f
#define EPSILON 0.001f
#define SEED 42
#define THREADS_PER_BLOCK 256

// Verifica erros das operações CUDA
#define CUDA_CHECK(call) do {                                      \
    cudaError_t err = call;                                        \
    if (err != cudaSuccess) {                                      \
        fprintf(stderr, "CUDA Error: %s (linha %d)\n",              \
                cudaGetErrorString(err), __LINE__);                 \
        exit(EXIT_FAILURE);                                        \
    }                                                              \
} while (0)

__global__ void compute_accelerations_kernel(
    Particle *p,
    unsigned int N,
    float epsilon_squared,
    unsigned int *max_a_squared
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N)
        return;

    float ax = 0.0f;
    float ay = 0.0f;
    float az = 0.0f;

    for (unsigned int j = 0; j < N; j++) {

        if (i != j) {

            float rx = p[i].x - p[j].x;
            float ry = p[i].y - p[j].y;
            float rz = p[i].z - p[j].z;

            float r_squared = rx * rx + ry * ry + rz * rz;

            float coef = p[j].mass /
                         powf(r_squared + epsilon_squared, 1.5f);

            ax -= coef * rx;
            ay -= coef * ry;
            az -= coef * rz;
        }
    }

    // Armazena as acelerações da partícula
    p[i].ax = ax;
    p[i].ay = ay;
    p[i].az = az;

    // Calcula o módulo da aceleração ao quadrado
    float a_squared = ax * ax + ay * ay + az * az;

    // Converte float positivo para representação unsigned int.
    // Isso permite utilizar atomicMax.
    atomicMax(max_a_squared, __float_as_uint(a_squared));
}

__global__ void integrate_first_kernel(
    Particle *p,
    unsigned int N,
    float dt
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N)
        return;

    p[i].x_old = p[i].x;
    p[i].y_old = p[i].y;
    p[i].z_old = p[i].z;

    p[i].x = p[i].x_old
           + p[i].vx * dt
           + 0.5f * p[i].ax * dt * dt;

    p[i].y = p[i].y_old
           + p[i].vy * dt
           + 0.5f * p[i].ay * dt * dt;

    p[i].z = p[i].z_old
           + p[i].vz * dt
           + 0.5f * p[i].az * dt * dt;
}

__global__ void integrate_kernel(
    Particle *p,
    unsigned int N,
    float dt,
    float dt_old
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N)
        return;

    float new_x = p[i].x
                + (p[i].x - p[i].x_old) * (dt / dt_old)
                + p[i].ax * dt * (dt + dt_old) / 2.0f;

    float new_y = p[i].y
                + (p[i].y - p[i].y_old) * (dt / dt_old)
                + p[i].ay * dt * (dt + dt_old) / 2.0f;

    float new_z = p[i].z
                + (p[i].z - p[i].z_old) * (dt / dt_old)
                + p[i].az * dt * (dt + dt_old) / 2.0f;

    p[i].x_old = p[i].x;
    p[i].y_old = p[i].y;
    p[i].z_old = p[i].z;

    p[i].x = new_x;
    p[i].y = new_y;
    p[i].z = new_z;
}

int main(int argc, char **argv) {

    if (argc != 3 && argc != 4) {
        fprintf(stderr,
                "Use: %s <num. of particles> <num. of steps> [-p]\n",
                argv[0]);
        exit(1);
    }

    int arg1 = atoi(argv[1]);
    int arg2 = atoi(argv[2]);

    if (arg1 <= 0 || arg2 <= 0) {
        fprintf(stderr,
                "Use: %s <num. of particles> <num. of steps> [-p]\n",
                argv[0]);
        exit(1);
    }

    int print_positions = (argc == 4 && strcmp(argv[3], "-p") == 0);

    unsigned int N = (unsigned int)arg1;
    unsigned int N_steps = (unsigned int)arg2;

    float dt, dt_old;
    float eta = ETA;
    float epsilon = EPSILON;
    unsigned int max_a_squared;

    // Inicialização das partículas na CPU
    Particle *p = generate_bodies(N, SEED);

    // Ponteiros de memória da GPU
    Particle *d_p = NULL;
    unsigned int *d_max_a_squared = NULL;

    // Quantidade de blocos CUDA
    unsigned int blocks =
        (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    struct timespec start, finish;
    double elapsed;

    clock_gettime(CLOCK_MONOTONIC, &start);

    // Alocação de memória na GPU
    CUDA_CHECK(cudaMalloc(
        (void **)&d_p,
        N * sizeof(Particle)
    ));

    CUDA_CHECK(cudaMalloc(
        (void **)&d_max_a_squared,
        sizeof(unsigned int)
    ));

    // Transfere as partículas da CPU para a GPU
    CUDA_CHECK(cudaMemcpy(
        d_p,
        p,
        N * sizeof(Particle),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemset(
        d_max_a_squared,
        0,
        sizeof(unsigned int)
    ));

    compute_accelerations_kernel<<<blocks, THREADS_PER_BLOCK>>>(
        d_p,
        N,
        epsilon * epsilon,
        d_max_a_squared
    );

    CUDA_CHECK(cudaGetLastError());

    // Recupera a maior aceleração ao quadrado
    CUDA_CHECK(cudaMemcpy(
        &max_a_squared,
        d_max_a_squared,
        sizeof(unsigned int),
        cudaMemcpyDeviceToHost
    ));

    float max_a;
    memcpy(&max_a, &max_a_squared, sizeof(max_a));
    max_a = sqrtf(max_a);

    dt = sqrtf(eta * epsilon / max_a);

    // Atualiza as posições na GPU
    integrate_first_kernel<<<blocks, THREADS_PER_BLOCK>>>(
        d_p,
        N,
        dt
    );

    CUDA_CHECK(cudaGetLastError());

    dt_old = dt;

    for (unsigned int step = 1; step < N_steps; step++) {

        // Reinicia o valor máximo
        CUDA_CHECK(cudaMemset(
            d_max_a_squared,
            0,
            sizeof(unsigned int)
        ));

        // Calcula as acelerações
        compute_accelerations_kernel<<<blocks, THREADS_PER_BLOCK>>>(
            d_p,
            N,
            epsilon * epsilon,
            d_max_a_squared
        );

        CUDA_CHECK(cudaGetLastError());

        // Recupera a maior aceleração ao quadrado
        CUDA_CHECK(cudaMemcpy(
            &max_a_squared,
            d_max_a_squared,
            sizeof(unsigned int),
            cudaMemcpyDeviceToHost
        ));

        memcpy(&max_a, &max_a_squared, sizeof(max_a));
        max_a = sqrtf(max_a);

        // Calcula o novo intervalo de tempo
        dt = sqrtf(eta * epsilon / max_a);

        // Atualiza as posições
        integrate_kernel<<<blocks, THREADS_PER_BLOCK>>>(
            d_p,
            N,
            dt,
            dt_old
        );

        CUDA_CHECK(cudaGetLastError());

        dt_old = dt;
    }

    // Transfere os resultados da GPU para a CPU
    CUDA_CHECK(cudaMemcpy(
        p,
        d_p,
        N * sizeof(Particle),
        cudaMemcpyDeviceToHost
    ));

    clock_gettime(CLOCK_MONOTONIC, &finish);

    elapsed = (double)(finish.tv_sec - start.tv_sec);
    elapsed += (double)(finish.tv_nsec - start.tv_nsec) * 1e-9;

    printf("%.9f\n", elapsed);

    if (print_positions) {
        for (unsigned int i = 0; i < N; i++) {
            printf("%.6f,%.6f,%.6f\n",
                   p[i].x,
                   p[i].y,
                   p[i].z);
        }
    }

    // Libera memória da GPU
    CUDA_CHECK(cudaFree(d_p));
    CUDA_CHECK(cudaFree(d_max_a_squared));

    // Libera memória da CPU
    free(p);

    return 0;
}