/* Third simulator: particle-by-particle genealogy (depth-first), no global event clock.
 *
 * Each ordinary particle (type i, born at t0) lives as type i for an Exp(1) time tau
 * (its transition clock). During [t0, min(t0+tau, T)) its divisions form a Poisson(1)
 * process; each division is ordinary w.p. 1-mu (push a new type-i particle) or an
 * alternative branch w.p. mu, successful w.p. ps (-> path has a mark before T).
 * At t0+tau < T it becomes type i+1 (push), or is removed if i = n.
 * The indicator "some successful mark before T" does not depend on exploration order,
 * so the search stops at the first success found.
 * RNG: splitmix64 used directly as the generator (different from the other simulators).
 *
 * usage: mc_dfs n mu ps T reps seed  -> prints reps marks
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

static uint64_t sm_state;
static inline uint64_t sm_next(void) {
    uint64_t z = (sm_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline double unif(void) { return (double)(sm_next() >> 11) * 0x1.0p-53; }
static inline double expo(void) { return -log1p(-unif()); }

typedef struct { int type; double t0; } part;

int main(int argc, char **argv) {
    if (argc != 7) { fprintf(stderr, "usage: n mu ps T reps seed\n"); return 1; }
    int n = atoi(argv[1]);
    double mu = atof(argv[2]), ps = atof(argv[3]), T = atof(argv[4]);
    long long reps = atoll(argv[5]);
    sm_state = strtoull(argv[6], 0, 10) * 0x2545F4914F6CDD1DULL + 12345;
    size_t cap = 1 << 16, top;
    part *stack = malloc(cap * sizeof(part));
    long long marks = 0;
    for (long long r = 0; r < reps; r++) {
        top = 0; stack[top++] = (part){0, 0.0};
        int marked = 0;
        while (top > 0 && !marked) {
            part p = stack[--top];
            double end = p.t0 + expo();             /* transition time */
            double stop = end < T ? end : T;
            double t = p.t0;
            for (;;) {
                t += expo();                          /* next division */
                if (t >= stop) break;
                if (unif() < mu) { if (unif() < ps) { marked = 1; break; } }
                else {
                    if (top == cap) { cap *= 2; stack = realloc(stack, cap * sizeof(part)); }
                    stack[top++] = (part){p.type, t};
                }
            }
            if (marked) break;
            if (end < T && p.type + 1 < n) {
                if (top == cap) { cap *= 2; stack = realloc(stack, cap * sizeof(part)); }
                stack[top++] = (part){p.type + 1, end};
            }
        }
        marks += marked;
    }
    printf("%lld %lld\n", reps, marks);
    free(stack);
    return 0;
}
