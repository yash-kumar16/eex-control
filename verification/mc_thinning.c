/* Independent exact simulator for the controlled marked branching process.
 *
 * Algorithmically different from the project's control_sim.py: instead of
 * resampling waiting times at control-segment boundaries, this uses
 * Lewis-Shedler thinning with a dominating per-particle rate R = 2 + max(v).
 * At each proposed event a particle is chosen uniformly, then
 *   q in [0,1)        division   (prob mu: alternative branch, success w.p. ps -> stop)
 *   q in [1,2)        transition (type n: removal)
 *   q in [2,2+v(t))   controlled removal
 *   otherwise         fictitious event (nothing happens)
 * RNG: xoshiro256** seeded by splitmix64 (not Mersenne Twister).
 *
 * usage: mc_thinning n mu ps T reps seed m v_0 ... v_{m-1}   (v in calendar order)
 * prints: reps marks extinct alive_at_T capped events
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint64_t st[4];
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t next_u64(void) {
    const uint64_t result = rotl(st[1] * 5, 7) * 9;
    const uint64_t t = st[1] << 17;
    st[2] ^= st[0]; st[3] ^= st[1]; st[1] ^= st[2]; st[0] ^= st[3];
    st[2] ^= t; st[3] = rotl(st[3], 45);
    return result;
}
static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline double unif(void) { return (double)(next_u64() >> 11) * 0x1.0p-53; } /* [0,1) */

int main(int argc, char **argv) {
    if (argc < 9) { fprintf(stderr, "usage: n mu ps T reps seed m v...\n"); return 1; }
    int n = atoi(argv[1]);
    double mu = atof(argv[2]), ps = atof(argv[3]), T = atof(argv[4]);
    long long reps = atoll(argv[5]);
    uint64_t seed = strtoull(argv[6], 0, 10);
    int m = atoi(argv[7]);
    if (argc != 8 + m) { fprintf(stderr, "expected %d control values\n", m); return 1; }
    double *v = malloc(sizeof(double) * m), vmax = 0.0;
    for (int j = 0; j < m; j++) { v[j] = atof(argv[8 + j]); if (v[j] > vmax) vmax = v[j]; }
    uint64_t sm = seed;
    for (int i = 0; i < 4; i++) st[i] = splitmix64(&sm);

    const double R = 2.0 + vmax, dt = T / m;
    const long long CAP = 4000000000LL;
    long long *z = calloc(n, sizeof(long long));
    long long marks = 0, extinct = 0, alive = 0, capped = 0, events = 0;
    for (long long rep = 0; rep < reps; rep++) {
        memset(z, 0, sizeof(long long) * n);
        z[0] = 1;
        long long N = 1, ev = 0;
        double t = 0.0;
        int outcome;
        for (;;) {
            if (N == 0) { outcome = 0; break; }
            t += -log1p(-unif()) / (R * (double)N);
            if (t >= T) { outcome = 1; break; }
            if (++ev > CAP) { outcome = 3; break; }
            long long r = (long long)(unif() * (double)N);
            if (r >= N) r = N - 1;
            int i = 0;
            while (r >= z[i]) { r -= z[i]; i++; }
            int seg = (int)(t / dt);
            if (seg >= m) seg = m - 1;
            double q = unif() * R;
            if (q < 1.0) {
                if (unif() < mu) { if (unif() < ps) { outcome = 2; break; } }
                else { z[i]++; N++; }
            } else if (q < 2.0) {
                z[i]--;
                if (i + 1 < n) z[i + 1]++; else N--;
            } else if (q < 2.0 + v[seg]) {
                z[i]--; N--;
            }
        }
        events += ev;
        if (outcome == 0) extinct++;
        else if (outcome == 1) alive++;
        else if (outcome == 2) marks++;
        else capped++;
    }
    printf("%lld %lld %lld %lld %lld %lld\n", reps, marks, extinct, alive, capped, events);
    free(z); free(v);
    return 0;
}
