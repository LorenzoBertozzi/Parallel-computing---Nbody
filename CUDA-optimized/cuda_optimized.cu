// CUDA/cuda_optimized.cu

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

// ============================================================
// VERIFICAÇÃO DE ERROS CUDA
// ============================================================

#define CUDA_CHECK(call) do {                                      \
    cudaError_t err = call;                                        \
    if (err != cudaSuccess) {                                      \
        fprintf(stderr, "CUDA Error: %s (linha %d)\n",              \
                cudaGetErrorString(err), __LINE__);                 \
        exit(EXIT_FAILURE);                                        \
    }                                                              \
} while (0)


// ============================================================
// KERNEL 1: CÁLCULO DAS ACELERAÇÕES COM SOA E SHARED MEMORY
// ============================================================

__global__ void compute_accelerations_kernel(
    const float *x,
    const float *y,
    const float *z,
    const float *mass,
    float *ax,
    float *ay,
    float *az,
    unsigned int N,
    float epsilon_squared,
    unsigned int *max_a_squared
) {
    // Índice global da partícula que será calculada
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Memória compartilhada para armazenar um bloco de partículas
    __shared__ float shared_x[THREADS_PER_BLOCK];
    __shared__ float shared_y[THREADS_PER_BLOCK];
    __shared__ float shared_z[THREADS_PER_BLOCK];
    __shared__ float shared_mass[THREADS_PER_BLOCK];

    // Cada thread mantém seus próprios acumuladores
    float aix = 0.0f;
    float aiy = 0.0f;
    float aiz = 0.0f;

    // Posição da partícula que esta thread está calculando
    float xi = 0.0f;
    float yi = 0.0f;
    float zi = 0.0f;

    bool valid = (i < N);

    if (valid) {
        xi = x[i];
        yi = y[i];
        zi = z[i];
    }

    // Percorre todas as partículas em blocos
    for (unsigned int tile = 0; tile < N; tile += blockDim.x) {

        unsigned int j = tile + threadIdx.x;

        // Carrega um grupo de partículas na memória compartilhada
        if (j < N) {
            shared_x[threadIdx.x] = x[j];
            shared_y[threadIdx.x] = y[j];
            shared_z[threadIdx.x] = z[j];
            shared_mass[threadIdx.x] = mass[j];
        }

        // Garante que todas as threads terminaram o carregamento
        __syncthreads();

        // Cada thread calcula as interações com o bloco carregado
        if (valid) {

            unsigned int tile_size = N - tile;

            if (tile_size > blockDim.x)
                tile_size = blockDim.x;

            for (unsigned int k = 0; k < tile_size; k++) {

                unsigned int global_j = tile + k;

                if (i != global_j) {

                    float rx = xi - shared_x[k];
                    float ry = yi - shared_y[k];
                    float rz = zi - shared_z[k];

                    float r_squared =
                        rx * rx + ry * ry + rz * rz;

                    // Forma equivalente a powf(dist2, 1.5f)
                    float dist2 = r_squared + epsilon_squared;

                    float coef = shared_mass[k] /
                                 (dist2 * sqrtf(dist2));

                    aix -= coef * rx;
                    aiy -= coef * ry;
                    aiz -= coef * rz;
                }
            }
        }

        // Garante que todas as threads terminaram de usar o tile
        // antes que ele seja substituído pelo próximo
        __syncthreads();
    }

    if (valid) {

        // Armazena as acelerações nos vetores SoA
        ax[i] = aix;
        ay[i] = aiy;
        az[i] = aiz;

        // Módulo da aceleração ao quadrado
        float a_squared =
            aix * aix + aiy * aiy + aiz * aiz;

        // Atualiza o maior valor encontrado
        atomicMax(
            max_a_squared,
            __float_as_uint(a_squared)
        );
    }
}


// ============================================================
// KERNEL 2: PRIMEIRA ATUALIZAÇÃO DAS POSIÇÕES
// ============================================================

__global__ void integrate_first_kernel(
    float *x,
    float *y,
    float *z,
    float *x_old,
    float *y_old,
    float *z_old,
    const float *vx,
    const float *vy,
    const float *vz,
    const float *ax,
    const float *ay,
    const float *az,
    unsigned int N,
    float dt
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N)
        return;

    x_old[i] = x[i];
    y_old[i] = y[i];
    z_old[i] = z[i];

    x[i] = x_old[i]
         + vx[i] * dt
         + 0.5f * ax[i] * dt * dt;

    y[i] = y_old[i]
         + vy[i] * dt
         + 0.5f * ay[i] * dt * dt;

    z[i] = z_old[i]
         + vz[i] * dt
         + 0.5f * az[i] * dt * dt;
}


// ============================================================
// KERNEL 3: ATUALIZAÇÃO DAS POSIÇÕES NOS PASSOS SEGUINTES
// ============================================================

__global__ void integrate_kernel(
    float *x,
    float *y,
    float *z,
    float *x_old,
    float *y_old,
    float *z_old,
    const float *ax,
    const float *ay,
    const float *az,
    unsigned int N,
    float dt,
    float dt_old
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N)
        return;

    float new_x =
        x[i]
        + (x[i] - x_old[i]) * (dt / dt_old)
        + ax[i] * dt * (dt + dt_old) / 2.0f;

    float new_y =
        y[i]
        + (y[i] - y_old[i]) * (dt / dt_old)
        + ay[i] * dt * (dt + dt_old) / 2.0f;

    float new_z =
        z[i]
        + (z[i] - z_old[i]) * (dt / dt_old)
        + az[i] * dt * (dt + dt_old) / 2.0f;

    x_old[i] = x[i];
    y_old[i] = y[i];
    z_old[i] = z[i];

    x[i] = new_x;
    y[i] = new_y;
    z[i] = new_z;
}


// ============================================================
// FUNÇÃO PRINCIPAL
// ============================================================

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

    int print_positions =
        (argc == 4 && strcmp(argv[3], "-p") == 0);

    unsigned int N = (unsigned int)arg1;
    unsigned int N_steps = (unsigned int)arg2;

    float dt, dt_old;
    float eta = ETA;
    float epsilon = EPSILON;
    unsigned int max_a_squared;

    // Inicializa as partículas na CPU
    Particle *p = generate_bodies(N, SEED);

    // ========================================================
    // PONTEIROS HOST - SOA
    // ========================================================

    float *h_x = NULL;
    float *h_y = NULL;
    float *h_z = NULL;

    float *h_x_old = NULL;
    float *h_y_old = NULL;
    float *h_z_old = NULL;

    float *h_vx = NULL;
    float *h_vy = NULL;
    float *h_vz = NULL;

    float *h_ax = NULL;
    float *h_ay = NULL;
    float *h_az = NULL;

    float *h_mass = NULL;

    // ========================================================
    // PONTEIROS DEVICE - SOA
    // ========================================================

    float *d_x = NULL;
    float *d_y = NULL;
    float *d_z = NULL;

    float *d_x_old = NULL;
    float *d_y_old = NULL;
    float *d_z_old = NULL;

    float *d_vx = NULL;
    float *d_vy = NULL;
    float *d_vz = NULL;

    float *d_ax = NULL;
    float *d_ay = NULL;
    float *d_az = NULL;

    float *d_mass = NULL;

    unsigned int *d_max_a_squared = NULL;

    size_t bytes = N * sizeof(float);

    unsigned int blocks =
        (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;


    // ========================================================
    // INÍCIO DA MEDIÇÃO
    // ========================================================

    struct timespec start, finish;
    double elapsed;

    clock_gettime(CLOCK_MONOTONIC, &start);


    // ========================================================
    // ALOCAÇÃO DOS VETORES NA CPU
    // ========================================================

    h_x = (float *)malloc(bytes);
    h_y = (float *)malloc(bytes);
    h_z = (float *)malloc(bytes);

    h_x_old = (float *)malloc(bytes);
    h_y_old = (float *)malloc(bytes);
    h_z_old = (float *)malloc(bytes);

    h_vx = (float *)malloc(bytes);
    h_vy = (float *)malloc(bytes);
    h_vz = (float *)malloc(bytes);

    h_ax = (float *)malloc(bytes);
    h_ay = (float *)malloc(bytes);
    h_az = (float *)malloc(bytes);

    h_mass = (float *)malloc(bytes);

    if (!h_x || !h_y || !h_z ||
        !h_x_old || !h_y_old || !h_z_old ||
        !h_vx || !h_vy || !h_vz ||
        !h_ax || !h_ay || !h_az ||
        !h_mass) {

        fprintf(stderr, "Erro ao alocar memoria na CPU.\n");
        exit(EXIT_FAILURE);
    }


    // ========================================================
    // CONVERSÃO AOS -> SOA
    // ========================================================

    for (unsigned int i = 0; i < N; i++) {

        h_x[i] = p[i].x;
        h_y[i] = p[i].y;
        h_z[i] = p[i].z;

        h_x_old[i] = p[i].x_old;
        h_y_old[i] = p[i].y_old;
        h_z_old[i] = p[i].z_old;

        h_vx[i] = p[i].vx;
        h_vy[i] = p[i].vy;
        h_vz[i] = p[i].vz;

        h_ax[i] = p[i].ax;
        h_ay[i] = p[i].ay;
        h_az[i] = p[i].az;

        h_mass[i] = p[i].mass;
    }


    // ========================================================
    // ALOCAÇÃO DE MEMÓRIA NA GPU
    // ========================================================

    CUDA_CHECK(cudaMalloc((void **)&d_x, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_y, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_z, bytes));

    CUDA_CHECK(cudaMalloc((void **)&d_x_old, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_y_old, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_z_old, bytes));

    CUDA_CHECK(cudaMalloc((void **)&d_vx, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_vy, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_vz, bytes));

    CUDA_CHECK(cudaMalloc((void **)&d_ax, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_ay, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_az, bytes));

    CUDA_CHECK(cudaMalloc((void **)&d_mass, bytes));

    CUDA_CHECK(cudaMalloc(
        (void **)&d_max_a_squared,
        sizeof(unsigned int)
    ));


    // ========================================================
    // TRANSFERÊNCIA DOS DADOS CPU -> GPU
    // ========================================================

    CUDA_CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z, bytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_x_old, h_x_old, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y_old, h_y_old, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z_old, h_z_old, bytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_vx, h_vx, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vy, h_vy, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vz, h_vz, bytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_ax, h_ax, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ay, h_ay, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_az, h_az, bytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_mass, h_mass, bytes, cudaMemcpyHostToDevice));


    // ========================================================
    // PRIMEIRO PASSO
    // ========================================================

    CUDA_CHECK(cudaMemset(
        d_max_a_squared,
        0,
        sizeof(unsigned int)
    ));

    compute_accelerations_kernel<<<blocks, THREADS_PER_BLOCK>>>(
        d_x, d_y, d_z,
        d_mass,
        d_ax, d_ay, d_az,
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
    // float max_a = sqrtf(__uint_as_float(max_a_squared));

    dt = sqrtf(eta * epsilon / max_a);

    // Atualiza as posições na GPU
    integrate_first_kernel<<<blocks, THREADS_PER_BLOCK>>>(
        d_x, d_y, d_z,
        d_x_old, d_y_old, d_z_old,
        d_vx, d_vy, d_vz,
        d_ax, d_ay, d_az,
        N,
        dt
    );

    CUDA_CHECK(cudaGetLastError());

    dt_old = dt;


    // ========================================================
    // PASSOS SEGUINTES
    // ========================================================

    for (unsigned int step = 1; step < N_steps; step++) {

        CUDA_CHECK(cudaMemset(
            d_max_a_squared,
            0,
            sizeof(unsigned int)
        ));

        compute_accelerations_kernel<<<blocks, THREADS_PER_BLOCK>>>(
            d_x, d_y, d_z,
            d_mass,
            d_ax, d_ay, d_az,
            N,
            epsilon * epsilon,
            d_max_a_squared
        );

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(
            &max_a_squared,
            d_max_a_squared,
            sizeof(unsigned int),
            cudaMemcpyDeviceToHost
        ));

        memcpy(&max_a, &max_a_squared, sizeof(max_a));
        max_a = sqrtf(max_a);

        dt = sqrtf(eta * epsilon / max_a);

        integrate_kernel<<<blocks, THREADS_PER_BLOCK>>>(
            d_x, d_y, d_z,
            d_x_old, d_y_old, d_z_old,
            d_ax, d_ay, d_az,
            N,
            dt,
            dt_old
        );

        CUDA_CHECK(cudaGetLastError());

        dt_old = dt;
    }


    // ========================================================
    // TRANSFERÊNCIA DOS RESULTADOS GPU -> CPU
    // ========================================================

    CUDA_CHECK(cudaMemcpy(
        h_x, d_x, bytes, cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaMemcpy(
        h_y, d_y, bytes, cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaMemcpy(
        h_z, d_z, bytes, cudaMemcpyDeviceToHost
    ));

    // Reconstitui as posições na estrutura original
    for (unsigned int i = 0; i < N; i++) {
        p[i].x = h_x[i];
        p[i].y = h_y[i];
        p[i].z = h_z[i];
    }


    // ========================================================
    // FINAL DA MEDIÇÃO
    // ========================================================

    clock_gettime(CLOCK_MONOTONIC, &finish);

    elapsed = (double)(finish.tv_sec - start.tv_sec);
    elapsed += (double)(finish.tv_nsec - start.tv_nsec) * 1e-9;

    printf("%.9f\n", elapsed);


    // ========================================================
    // IMPRESSÃO DAS POSIÇÕES
    // ========================================================

    if (print_positions) {

        for (unsigned int i = 0; i < N; i++) {

            printf("%.6f,%.6f,%.6f\n",
                   p[i].x,
                   p[i].y,
                   p[i].z);
        }
    }


    // ========================================================
    // LIBERAÇÃO DA MEMÓRIA DA GPU
    // ========================================================

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_z));

    CUDA_CHECK(cudaFree(d_x_old));
    CUDA_CHECK(cudaFree(d_y_old));
    CUDA_CHECK(cudaFree(d_z_old));

    CUDA_CHECK(cudaFree(d_vx));
    CUDA_CHECK(cudaFree(d_vy));
    CUDA_CHECK(cudaFree(d_vz));

    CUDA_CHECK(cudaFree(d_ax));
    CUDA_CHECK(cudaFree(d_ay));
    CUDA_CHECK(cudaFree(d_az));

    CUDA_CHECK(cudaFree(d_mass));
    CUDA_CHECK(cudaFree(d_max_a_squared));


    // ========================================================
    // LIBERAÇÃO DA MEMÓRIA DA CPU
    // ========================================================

    free(h_x);
    free(h_y);
    free(h_z);

    free(h_x_old);
    free(h_y_old);
    free(h_z_old);

    free(h_vx);
    free(h_vy);
    free(h_vz);

    free(h_ax);
    free(h_ay);
    free(h_az);

    free(h_mass);

    free(p);

    return 0;
}