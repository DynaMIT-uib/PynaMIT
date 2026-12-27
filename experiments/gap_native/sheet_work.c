/* Native gap work against equivalent sheets K = -rhat x grad Y.
 * Use Kompe's normalized recurrence coefficients and cosine/sine
 * order. Either store both components or directly project the
 * field-aligned horizontal current per unit radial current onto K.
 * The caller supplies nonpolar nodes and a complete degree range.
 */
#include <math.h>
#include <stddef.h>

void sheet_work(size_t count, size_t degree, const double *a,
                const double *b, const double *theta, const double *phi,
                const double *tangent, int project, int scalar, double *work)
{
    const size_t modes = degree * (degree + 2);
    const size_t cosine = (degree + 1) * (degree + 2) / 2 - 1;
    for (size_t i = 0; i < count; i++) {
        const double s = sin(theta[i]), c = cos(theta[i]);
        double *south = work + modes * i;
        double *east = project ? NULL : south + count * modes;
        double *value = scalar ? south + 2 * count * modes : NULL;
        const double t = project ? tangent[i] : 0.;
        const double u = project ? tangent[count + i] : 0.;
        double pmm = 1., dmm = 0.;
        for (size_t m = 0; m <= degree; m++) {
            const double x = cos(m * phi[i]), y = sin(m * phi[i]);
            const double factor = m / s;
            double p = pmm, dp = dmm, prev = 0., dprev = 0.;
            for (size_t n = m; n <= degree; n++) {
                const size_t j = n * (n + 1) / 2 + m;
                if (n > m) {
                    const double next = a[j] * c * p - b[j] * prev;
                    const double dnext = a[j] * (c * dp - s * p) - b[j] * dprev;
                    prev = p;
                    dprev = dp;
                    p = next;
                    dp = dnext;
                }
                if (!n) continue;
                /* K_theta = d_phi Y / sin(theta), K_phi = -d_theta Y. */
                const double kt = -factor * p * y, kp = -dp * x;
                south[j - 1] = project ? kt * t + kp * u : kt;
                if (!project) east[j - 1] = kp;
                if (scalar) value[j - 1] = p * x;
                if (m) {
                    const size_t k = cosine + j - n - 1;
                    const double st = factor * p * x, sp = -dp * y;
                    south[k] = project ? st * t + sp * u : st;
                    if (!project) east[k] = sp;
                    if (scalar) value[k] = p * y;
                }
            }
            if (m < degree) {
                const double diagonal = a[(m + 1) * (m + 4) / 2];
                dmm = diagonal * (s * dmm + c * pmm);
                pmm *= diagonal * s;
            }
        }
    }
}
