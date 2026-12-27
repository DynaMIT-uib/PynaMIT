/* Ratios of squared chords for the IGRF subtraction potential.
 * Each target is paired with either one source row or the
 * trigonometric interpolant of a row about its own longitude.
 * Use differences even for the far contribution. Coincident
 * nodes of the far contribution are replaced by resolved rows.
 */
#include <stddef.h>

static inline double chord(const double *a, const double *b)
{
    const double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return x*x + y*y + z*z;
}

void chord_ratio(size_t count, size_t samples, const size_t *column,
                 const double *x, const double *u,
                 const double *X, const double *U, double *ratio)
{
    for (size_t i = 0; i < count; i++) {
        const size_t start = 3 * samples * column[i];
        for (size_t j = 0; j < samples; j++) {
            const size_t k = start + 3 * j;
            const double dx = chord(x + 3*i, X + k);
            const double du = chord(u + 3*i, U + k);
            ratio[i*samples+j] = (dx && du) ? du / dx : 1.;
        }
    }
}
