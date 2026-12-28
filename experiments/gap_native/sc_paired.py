"""Compare two axial returns under one imposed incoming characteristic.

The archived wall fixes normal flux in the MHD solution. Its artificial
shielding current must be excluded from the one-way ground calculation.
Use the same transfer per unit regular exterior field in both cases.
"""

from typing import NamedTuple

import numpy as np
from kompe.constants import MU0

from .sc_earth import RI, SPHERE
from .sc_return import radial_return


class Sources(NamedTuple):
    """Regular exterior fields per unit incoming magnetic amplitude."""

    unit: np.ndarray  # at the inner gate in the coupled reference normalization
    locked: np.ndarray  # at the gate per unit inward at the driving surface
    coupled: np.ndarray
    matched: np.ndarray  # absorbing control only

    def ground(self, incident, response):
        """Drive every branch with the same incident spectrum.

        Response is ground field per unit coupled inward amplitude
        at the lower gate. Divide out its exterior source before
        applying either propagated driver. Frequency comes first.
        """
        incident, response = np.asarray(incident), np.asarray(response)
        if incident.shape != self.unit.shape or response.shape[:1] != self.unit.shape:
            raise ValueError("Match the source, incident and response frequencies.")
        scale = incident / self.unit
        shape = (-1,) + (1,) * (response.ndim - 1)
        return {
            name: response * (scale * getattr(self, name)).reshape(shape)
            for name in ("locked", "coupled", "matched")
        }


def regular_field(radial, tangential):
    """Cancel the dipole image. Use tangential = -B_theta/sin(theta)."""
    return (radial + 2 * tangential) / 3


def paired_sources(s, radius, speed, reflected, *, inner_speed=None, outer_speed=None):
    """Transport one axial input from the last radius to the first.

    Use SI units. The coupled reflection coefficient is referenced to
    inner_speed and the specified exterior input to outer_speed.
    Match both B and E if propagation uses other speeds at either end.
    """
    s, radius, speed, reflected = (np.asarray(x) for x in (s, radius, speed, reflected))
    if (
        not np.isrealobj(speed)
        or not np.isrealobj(radius)
        or s.ndim != 1
        or s.size == 0
        or reflected.shape != s.shape
        or not np.isfinite(reflected).all()
        or np.any(abs(reflected) > 1 + 1e-12)
        or radius.ndim != 1
        or len(radius) < 2
        or speed.shape != radius.shape
        or not np.all(np.isfinite(s))
        or np.any(s.real <= 0)
        or not np.all(np.isfinite(speed))
        or np.any(speed <= 0)
        or not np.all(np.isfinite(radius))
        or np.any(radius <= 0)
    ):
        raise ValueError(
            "Use positive radii and speeds, Re(s)>0 and a passive return per frequency."
        )
    inside = speed[0] if inner_speed is None else inner_speed
    outside = speed[-1] if outer_speed is None else outer_speed
    if (
        np.ndim(inside)
        or np.ndim(outside)
        or not np.isrealobj([inside, outside])
        or not np.all(np.isfinite([inside, outside]))
        or min(inside, outside) <= 0
    ):
        raise ValueError("Use positive finite reference speeds.")

    def drive(load, c):
        br = 2 * c * (1 - load) / (s * radius[0])
        return regular_field(br, 1 + load)

    def transmit(load):
        response, inward = radial_return(s, radius, speed, 1, load)
        outer = response[:, -1]
        norm = ((1 + outer) + (1 - outer) * speed[-1] / outside) / 2
        return inward[:, 0] / norm

    # For unit inward at the coupled reference impedance, B_t=1+R
    # and E_phi=c(R-1). Use both fields in the propagation basis.
    factor = ((1 + reflected) + (1 - reflected) * inside / speed[0]) / 2
    load = (1 + reflected) / factor - 1
    unit = drive(reflected, inside)
    return Sources(
        unit,
        transmit(1.0) * drive(1.0, speed[0]),
        transmit(load) * unit / factor,
        transmit(0.0) * drive(0.0, speed[0]),
    )


def axial_primary(potential, earth):
    """Return regular axial Br at RE from the total RI potential.

    Input potential is amperes per nT incident. Earth is minus induced
    over applied Br at SPHERE, degree one. Output is nT per nT.
    """
    q = np.asarray(earth) * (SPHERE / RI) ** 3
    return -1.0e9 * MU0 / RI * potential / (1 + q / 2)


def station_response(primary, earth, regular, image):
    """Synthesize complex station fields from regular Br at RE.

    Frequency is first. The last axis indexes harmonics. The rows are
    regular and perfect-conductor fields from ground_rows.
    Earth contains minus the radial reflection at SPHERE per harmonic.
    """
    primary, earth, regular, image = (np.asarray(x) for x in (primary, earth, regular, image))
    if (
        primary.ndim != 2
        or earth.shape != primary.shape
        or regular.ndim != 3
        or image.shape != regular.shape
        or regular.shape[-1] != primary.shape[-1]
    ):
        raise ValueError("Match station rows and harmonic Earth responses.")
    # The image rows already include the continuation from SPHERE.
    return (
        primary @ regular.reshape(-1, primary.shape[-1]).T
        + (primary * earth) @ (image - regular).reshape(-1, primary.shape[-1]).T
    ).reshape(len(primary), *regular.shape[:-1])
