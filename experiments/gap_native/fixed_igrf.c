/* Fixed-epoch internal IGRF synthesis for tracing. The coefficients
 * include Schmidt factors and are in tesla. Angles are in radians.
 * Accumulate one point at a time, without point-by-harmonic arrays.
 */
#include <math.h>
#include <stddef.h>

enum { N = 13 };

void igrf_field(size_t count, const double coeff[N + 1][N + 1][3],
                const double *rho, const double *theta, const double *phi,
                double *field)
{
    for (size_t i = 0; i < count; i++) {
        const double c = cos(theta[i]), s = sin(theta[i]);
        double br = 0., bt = 0., bp = 0.;
        double pmm = 1., dmm = 0.;
        double radial = rho[i] * rho[i];
        for (int m = 0; m <= N; m++) {
            const double u = cos(m * phi[i]), v = sin(m * phi[i]);
            double p = pmm, dp = dmm, prev = 0., dprev = 0.;
            double scale = radial;
            for (int n = m; n <= N; n++) {
                const double *term = coeff[m][n];
                if (n > m) {
                    /* P_nm = c P_(n-1)m - k_nm P_(n-2)m. */
                    const double next = c * p - term[2] * prev;
                    const double dnext = c * dp - s * p - term[2] * dprev;
                    prev = p;
                    dprev = dp;
                    p = next;
                    dp = dnext;
                    scale *= rho[i];
                }
                /* -grad V, V_nm = a (a/r)^(n+1) P_nm (g u + h v). */
                const double g = term[0], h = term[1];
                const double gh = scale * (g * u + h * v);
                br += (n + 1) * p * gh;
                bt -= dp * gh;
                bp += m * p * scale * (g * v - h * u);
            }
            dmm = s * dmm + c * pmm;
            pmm *= s;
            radial *= rho[i];
        }
        field[i] = br;
        field[count + i] = bt;
        field[2 * count + i] = bp / s;
    }
}
