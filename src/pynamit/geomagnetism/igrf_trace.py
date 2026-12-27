"""Fixed-epoch geocentric IGRF synthesis for repeated tube tracing.

A traced chart requires thousands of Runge–Kutta stages, sometimes
with tens of thousands of points at distinct radii. Interpolate the
provider's coefficients once. Stream the same Schmidt recurrence
over degrees so CPU workspace scales with the number of points.
"""

import numpy as np
from ppigrf import ppigrf

from pynamit.geomagnetism.field_lines import TracedMainField
from pynamit.geomagnetism.main_field import MainField


class IGRFTraceField(TracedMainField):
    """Trace the native ppigrf field with fixed-epoch coefficients."""

    def __init__(self, main_field, inner_radius, **kwargs):
        """Retain the provider for the frame and labels."""
        if type(main_field) is not MainField or main_field.kind != "igrf":
            raise ValueError("Use the native IGRF provider for fixed-epoch synthesis.")
        super().__init__(main_field, inner_radius, **kwargs)
        epoch = main_field.epoch_datetime
        g, h = ppigrf.read_shc(ppigrf.shc_fn)
        if not g.index[0] <= epoch <= g.index[-1]:
            raise ValueError("The requested epoch is outside the ppigrf coefficient table.")
        index = g.index.union([epoch])
        g = g.reindex(index).interpolate(method="time").loc[epoch]
        h = h.reindex(index).interpolate(method="time").loc[epoch]

        # Absorb Schmidt factors and nT to T in the Gauss coefficients.
        degree = max(n for n, m in g.keys())
        terms = np.zeros((degree + 1, degree + 1, 3))
        zonal = 1e-9
        for n in range(1, degree + 1):
            zonal *= (2 * n - 1) / n
            norm = zonal
            for m in range(n + 1):
                if m:
                    norm *= np.sqrt((n - m + 1) * (1 + (m == 1)) / (n + m))
                k = ((n - 1) ** 2 - m**2) / ((2 * n - 1) * (2 * n - 3))
                terms[m, n] = norm * g[n, m], norm * h[n, m], k
        self._terms = terms

    def field_components(self, r, theta, phi):
        """Geocentric radial, south and east field in T at m and deg."""
        r, theta, phi = np.broadcast_arrays(
            np.asarray(r, float),
            np.radians(np.asarray(theta, float)),
            np.radians(np.asarray(phi, float)),
        )
        rho = (1e3 * ppigrf.RE) / r
        c, s = np.cos(theta), np.sin(theta)
        br, bt, bp = 0.0, 0.0, 0.0
        diagonal = 1.0
        radial = rho**2
        for m, row in enumerate(self._terms):
            # For m > 0 use p = P_nm / sin(theta), dp = dP_nm/dtheta.
            # Factoring out sin(theta) also gives a finite polar limit.
            cm, sm = np.cos(m * phi), np.sin(m * phi)
            p, dp = diagonal, m * c * diagonal
            P = s * p if m else p
            prev, dprev = 0.0, 0.0
            scale = radial
            for n, (g, h, k) in enumerate(row[m:], start=m):
                if n > m:
                    dp, dprev = c * dp - s * P - k * dprev, dp
                    p, prev = c * p - k * prev, p
                    P = s * p if m else p
                    scale = scale * rho
                # -grad V for V_nm = a (a/r)^(n+1) P_nm (g cm + h sm).
                gh = scale * (g * cm + h * sm)
                br += (n + 1) * P * gh
                bt -= dp * gh
                if m:
                    bp += m * scale * p * (g * sm - h * cm)
            if m:
                diagonal = diagonal * s
            radial = radial * rho
        return br, bt, bp
