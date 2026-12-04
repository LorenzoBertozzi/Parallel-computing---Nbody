//generate.h

#ifndef GENERATE_H
#define GENERATE_H

// estrutra das particulas

typedef struct {
    float x, y, z;
    float x_old, y_old, z_old;
    float vx, vy, vz;
    float ax, ay, az;
    float mass;
} Particle;

// alocar e inicializar o vetor de particulas
#ifdef __cplusplus
extern "C" {
#endif

Particle *generate_bodies(unsigned int N, unsigned int seed);

#ifdef __cplusplus
}
#endif

#endif
