#ifndef GENERATE_H
#define GENERATE_H

//AOS (array of structures) representation of a particle. Each particle has a position (x, y, z), an old position (x_old, y_old, z_old), a velocity (vx, vy, vz), an acceleration (ax, ay, az), and a mass.
typedef struct {
    float x, y, z;
    float x_old, y_old, z_old;
    float vx, vy, vz;
    float ax, ay, az;
    float mass;
} Particle;

/*
//SOA (structure of arrays) representation of a particle. Each particle has a position (x, y, z), an old position (x_old, y_old, z_old), a velocity (vx, vy, vz), an acceleration (ax, ay, az), and a mass.
typedef struct {
    float *x, *y, *z;
    float *x_old, *y_old, *z_old;
    float *vx, *vy, *vz;
    float *ax, *ay, *az;
    float *mass;
} Particle;
*/

#ifdef __cplusplus
extern "C" {
#endif

Particle *generate_bodies(unsigned int N, unsigned int seed);

#ifdef __cplusplus
}
#endif

#endif
