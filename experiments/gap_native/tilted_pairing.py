"""Hybrid toroidal pairing on a tilted deformed dipole.

The non-axisymmetric benchmark with a known answer. The field is the
deformed dipole of ``hybrid_dynamics`` (dipole plus a 10 % axial
octupole) tilted by ``TILT`` about the model x axis, so that it is
axisymmetric about a tilted axis. Its labels are taken in the untilted
centered-dipole frame (the frame of the reference shells): field lines
keep their apex latitude, but the apex longitude in the untilted frame
is a nonuniform function of the longitude about the tilted axis. The
label rules therefore place the traced nodes nonuniformly along every
row: the pulled-back measures carry genuine higher Fourier orders and
the kernel correction varies along the rows, while rotating the
reference with the field would have restored the axisymmetric case.

The exact answer: the same items (functions of these labels) evaluated
on the product grid of the tilted frame, where the exact pairing
applies; the items' alpha and sheet currents come from the untilted
labels, the latter per unit tilted longitude (``_untilted_items``).

Two studies. ``pairing`` (default) compares single shells. Arguments:
longitude counts of the hybrid (16 32), ``reference=64`` (longitudes of
the exact reference; it is compared with half as many), ``tilt=30``
(degrees) and ``caps=56`` and ``closed=48`` (tau nodes of the hybrid;
the reference keeps 56 and 48). ``inductance`` compares the full H and
F (``gap_inductance``, the IGRF route: toroidal part by subtraction,
poloidal sources projected on the traced shells) with the exact
construction, for spherical harmonics in the model frame up to
``degree=10``, ``longitudes=48`` for the poloidal projections and 32 for
the toroidal part. ``ionosphere`` compares the closure sheets on R_I
(the IGRF route: by subtraction) through the Pedersen and Hall loads,
the forcing of a potential and a rotational field, and the weak
divergence, with ``caps=56``, ``closed=48`` and 32 longitudes. Run
from the repository root::

    export PYTHONPATH=src:../kompe/src
    python -m experiments.gap_native.tilted_pairing 16 32 reference=64
    python -m experiments.gap_native.tilted_pairing inductance degree=10
    python -m experiments.gap_native.tilted_pairing ionosphere
"""

import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from kompe import SHBasis

from experiments.gap_native import operators as O
from experiments.gap_native.hybrid_dynamics import Octupole
from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import TracedMainField, _dipole_frame
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_currents import (
    current_free_basis,
    gap_current_items,
    gap_footprint_grids,
    net_radial_current,
)
from pynamit.simulation.electrodynamics.gap_ionosphere import (
    gap_ionosphere_currents,
    gap_ionospheric_forcing,
    gap_ionospheric_load,
)

RESULTS = Path(__file__).parent / "results" / "tilted_pairing_2026-12-12.json"
TILT = 30.0  # degrees, about the model x axis
CAPS, CLOSED = 56, 48
# Shells: low (strongest deformation), middle and upper.
SHELLS = (6655.0e3, 8000.0e3, 9112.0e3)


def _rotation(tilt):
    """Return the rotation about x by ``tilt`` degrees (3, 3)."""
    c, s = np.cos(np.deg2rad(tilt)), np.sin(np.deg2rad(tilt))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _unit(theta, phi):
    """Return unit vectors (3, ...) at colatitudes, longitudes (deg)."""
    t, p = np.deg2rad(np.asarray(theta, dtype=float)), np.deg2rad(np.asarray(phi, dtype=float))
    return np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)))


class TiltedOctupole:
    """The deformed dipole rotated by ``_rotation(tilt)`` (model frame).

    ``labels`` is the frame (rows x, y, z) in which the traced field
    takes its longitude labels; it only sets the first guess of the
    footprints of given labels (``magnetic_to_geographic_coordinates``).
    None means the field's own centered-dipole (tilted) frame.
    """

    def __init__(self, tilt=TILT, labels=None):
        self.symmetric = Octupole()
        self.rotation = _rotation(tilt)
        self.axis = self.rotation[:, 2]
        self.labels = _dipole_frame(self) if labels is None else np.asarray(labels)

    def __getattr__(self, name):
        """Delegate to the untilted dipole (kind, frame conversions)."""
        return getattr(self.__dict__["symmetric"], name)

    def field_components(self, r, theta, phi):
        """Return (B_r, B_theta, B_phi) at model coordinates (deg)."""
        n = _unit(theta, phi)
        local = np.einsum("ji,j...->i...", self.rotation, n)
        t = np.arccos(np.clip(local[2], -1.0, 1.0))
        p = np.arctan2(local[1], local[0])
        Br, Bt, Bp = self.symmetric.field_components(r, np.rad2deg(t), np.rad2deg(p))
        st, ct, sp, cp = np.sin(t), np.cos(t), np.sin(p), np.cos(p)
        field = (
            np.asarray(Br) * local
            + np.asarray(Bt) * np.stack((ct * cp, ct * sp, -st))
            + np.asarray(Bp) * np.stack((-sp, cp, np.zeros_like(p)))
        )
        field = np.einsum("ij,j...->i...", self.rotation, field)
        t0 = np.deg2rad(np.asarray(theta, dtype=float))
        p0 = np.deg2rad(np.asarray(phi, dtype=float))
        theta_hat = np.stack((np.cos(t0) * np.cos(p0), np.cos(t0) * np.sin(p0), -np.sin(t0)))
        phi_hat = np.stack((-np.sin(p0), np.cos(p0), np.zeros_like(p0)))
        return (
            np.sum(field * n, axis=0),
            np.sum(field * theta_hat, axis=0),
            np.sum(field * phi_hat, axis=0),
        )

    def evaluate(self, grid, radius):
        """Return the field on a grid (3, points)."""
        return np.stack(self.field_components(radius, grid.theta, grid.phi))

    def apex_direction(self, longitude):
        """Return apex directions (3, n) of label longitudes (degrees).

        Apexes lie on the symmetric equator; the label longitude is
        their longitude in the label frame.
        """
        x, y, z = self.labels
        c, s = np.cos(np.deg2rad(longitude)), np.sin(np.deg2rad(longitude))
        w = -(c * (x @ self.axis) + s * (y @ self.axis)) / (z @ self.axis)
        v = c * x[:, None] + s * y[:, None] + w * z[:, None]
        return v / np.linalg.norm(v, axis=0)

    def magnetic_to_geographic_coordinates(self, latitude, longitude):
        """Return a first guess of GEO footprints of labels (deg)."""
        latitude = np.asarray(latitude, dtype=float)
        shape = np.broadcast(latitude, np.asarray(longitude)).shape
        latitude = np.broadcast_to(latitude, shape).ravel()
        longitude = np.broadcast_to(np.asarray(longitude, dtype=float), shape).ravel()
        e = self.apex_direction(longitude)
        lat = np.deg2rad(latitude)
        point = np.cos(lat) * e + np.sin(lat) * self.axis[:, None]
        mlat = np.rad2deg(np.arcsin(np.clip(point[2], -1.0, 1.0)))
        mlon = np.rad2deg(np.arctan2(point[1], point[0]))
        glat, glon = self.symmetric.model_to_geo_coordinates(mlat, mlon)
        return np.asarray(glat).reshape(shape), np.asarray(glon).reshape(shape)


def fields(tilt=TILT):
    """Return the traced field with untilted labels, and aligned."""
    untilted = _dipole_frame(MainField(kind="dipole", epoch=2020, B0=O.BE))
    misaligned = TracedMainField(TiltedOctupole(tilt, labels=untilted), O.RI, step=1e-2)
    misaligned.frame = untilted
    aligned = TracedMainField(TiltedOctupole(tilt), O.RI, step=1e-2)
    return misaligned, aligned


def _label_longitude(aligned, misaligned, longitude):
    """Return untilted labels of aligned label longitudes and d/dlon."""

    def untilted(lon):
        local = misaligned.frame @ aligned.base.apex_direction(lon)
        return np.rad2deg(np.arctan2(local[1], local[0]))

    delta = 1e-4
    step = (untilted(longitude + delta) - untilted(longitude - delta) + 180.0) % 360.0 - 180.0
    return untilted(longitude) % 360.0, step / (2.0 * delta)


@contextmanager
def _untilted_items(misaligned, aligned):
    """Evaluate items with the untilted labels while in the context.

    On footprints of the aligned field, alpha comes from the untilted
    labels and sheet currents are converted to current per unit aligned
    longitude.
    """
    fac, sheet_current = G.fac_rule_matrix, G.sheet_current_matrix

    def alpha(items_, rule, region, separatrix):
        labels, _ = _label_longitude(aligned, misaligned, rule["longitude"])
        return fac(items_, dict(rule, longitude=labels), region, separatrix)

    def currents(items_, longitude, kind):
        labels, derivative = _label_longitude(aligned, misaligned, np.asarray(longitude))
        return sheet_current(items_, labels, kind) * derivative[:, None]

    G.fac_rule_matrix, G.sheet_current_matrix = alpha, currents
    try:
        yield
    finally:
        G.fac_rule_matrix, G.sheet_current_matrix = fac, sheet_current


def reference_pairing(misaligned, aligned, items, radius, longitudes):
    """Return the exact pairing of the items on the aligned grid."""
    with _untilted_items(misaligned, aligned):
        caps = G.gap_cap_footprints(aligned, items, O.RI, O.RM15, CAPS, longitudes)
        parts, sheets = G.gap_shell_quadrature(aligned, items, O.RI, O.RM15, radius, caps, CLOSED)
    return G.shell_current_pairing(parts, sheets, radius)


def hybrid_pairing(misaligned, items, radius, longitudes, caps=CAPS, closed=CLOSED):
    """Return the hybrid pairing and the pulled-back spectra."""
    dipole = MainField(kind="dipole", epoch=2020, B0=O.BE)
    traced = G.gap_cap_footprints(misaligned, items, O.RI, O.RM15, caps, longitudes)
    base = G.gap_cap_footprints(dipole, items, O.RI, O.RM15, caps, longitudes)
    parts, sheets = G.gap_shell_quadrature(misaligned, items, O.RI, O.RM15, radius, traced, closed)
    ref_parts, ref_sheets = G.gap_shell_quadrature(
        dipole, items, O.RI, O.RM15, radius, base, closed
    )
    # Fourier content of the pulled-back measures beyond the items'
    # orders (the axisymmetric case has none).
    high, total = 0.0, 0.0
    for part, ref in zip(parts, ref_parts, strict=True):
        if part["grid"] is None:
            continue
        pulled = part["jr"] * (part["solid_angle"] / ref["solid_angle"])[None]
        spectrum = np.abs(np.fft.rfft(pulled * ref["solid_angle"][None], axis=-1)) ** 2
        high, total = high + spectrum[..., 2:].sum(), total + spectrum.sum()
    pairing = G.shell_current_pairing_by_subtraction(parts, sheets, ref_parts, ref_sheets, radius)
    return pairing, high / total


def errors(value, exact):
    """Compare energies and reproduce the handoff's unscaled range.

    Retain the unscaled result only to identify the effect of the
    original rank test on the sandbox benchmarks.
    """
    out = O.energy_difference(value - exact, exact)
    d = np.sqrt(np.diag(exact))
    keep = d > 1e-12 * d.max()
    sub = np.ix_(keep, keep)
    w, V = np.linalg.eigh(exact[sub])
    good = w > 1e-10 * w.max()
    P = V[:, good] / np.sqrt(w[good])
    energy = np.linalg.eigvalsh(P.T @ value[sub] @ P) - 1.0
    out["handoff unscaled range"] = [float(energy.min()), float(energy.max())]
    out["handoff unscaled rank"] = int(np.sum(good))
    return out


def inductance_pieces(degree=10, tilt=TILT, longitudes=48, toroidal_longitudes=32, shells=None):
    """Return the per-shell pieces of H for the untilted-label items.

    The traced route is the IGRF one: the toroidal part by subtraction
    against a centered dipole (``gap_toroidal_inductance``), the
    poloidal sources projected on the traced shells
    (``gap_poloidal_sources``). The exact construction evaluates the
    same items on the aligned product grid. Harmonics are in the model
    frame, up to ``degree`` in degree and order. ``shells`` selects
    shells of the radial rule, so that subsets can run apart.
    """
    misaligned, aligned = fields(tilt)
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=6)
    basis = SHBasis(degree, degree)
    rule = G.gap_radial_rule(O.RI, O.RM15, degree)
    dipole = MainField(kind="dipole", epoch=2020, B0=O.BE)
    common = {"cap_count": CAPS, "closed_count": CLOSED, "shells": shells}
    pieces = {
        "traced toroidal": G.gap_toroidal_inductance(
            misaligned,
            items,
            O.RI,
            O.RM15,
            rule,
            longitude_count=toroidal_longitudes,
            reference_field=dipole,
            **common,
        ),
        "traced sources": G.gap_poloidal_sources(
            misaligned, items, O.RI, O.RM15, basis, rule, longitude_count=longitudes, **common
        ),
    }
    with _untilted_items(misaligned, aligned):
        pieces["exact toroidal"] = G.gap_toroidal_inductance(
            aligned, items, O.RI, O.RM15, rule, longitude_count=longitudes, **common
        )
        pieces["exact sources"] = G.gap_poloidal_sources(
            aligned, items, O.RI, O.RM15, basis, rule, longitude_count=longitudes, **common
        )
    return pieces


def inductance_pair(pieces, degree=10, tilt=TILT):
    """Return H and F (traced route, exact) from all shells' pieces."""
    misaligned, _ = fields(tilt)
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=6)
    basis = SHBasis(degree, degree)
    rule = G.gap_radial_rule(O.RI, O.RM15, degree)
    out = []
    for name in ("traced", "exact"):
        out.append(
            G.gap_inductance(
                misaligned,
                items,
                O.RI,
                O.RM15,
                basis,
                equivalent_degree=degree,
                radial_rule=rule,
                toroidal=pieces[f"{name} toroidal"],
                sources=pieces[f"{name} sources"],
            )
        )
    grids = gap_footprint_grids(misaligned, O.RI, O.RM15, 2000)
    free = current_free_basis(net_radial_current(items, misaligned, grids, O.RI, O.RM15))
    return out[0], out[1], free


def compare_inductance(traced, exact, free):
    """Return energy and linkage differences of the full H and F.

    Energies over current-free circuit combinations and the equivalent
    currents, relative to the exact H (the review's epsilon): of H
    itself and of its toroidal and poloidal parts, so that each part's
    error is measured against the energy that a combination carries.
    """
    n = free.shape[0]
    extra = exact["H"].shape[0] - n
    basis = np.block(
        [[free, np.zeros((n, extra))], [np.zeros((extra, free.shape[1])), np.eye(extra)]]
    )
    norm = basis.T @ exact["H"] @ basis
    out = {"H": errors(basis.T @ traced["H"] @ basis, norm)}
    toroidal = np.zeros_like(exact["H"])
    toroidal[:n, :n] = traced["toroidal"] - exact["toroidal"]
    out["epsilon, toroidal part"] = O.energy_difference(basis.T @ toroidal @ basis, norm)[
        "epsilon"
    ]
    poloidal = traced["poloidal"] - exact["poloidal"]
    out["epsilon, poloidal part"] = O.energy_difference(basis.T @ poloidal @ basis, norm)[
        "epsilon"
    ]
    for name in ("F", "P_inner", "P_outer"):
        scale = np.max(np.abs(exact[name]), axis=0, keepdims=True)
        scale = np.where(scale > 0.0, scale, 1.0)
        out[name] = float(np.max(np.abs(traced[name] - exact[name]) / scale))
    # Instantaneous response to a unit jump of every external harmonic,
    # Delta y = -H^-1 F Delta e, in the energy norm of the exact H.
    jumps = [
        -np.linalg.solve(basis.T @ model["H"] @ basis, basis.T @ model["F"])
        for model in (traced, exact)
    ]
    difference = jumps[0] - jumps[1]
    size = np.einsum("ik,ij,jk->k", jumps[1], norm, jumps[1])
    error = np.einsum("ik,ij,jk->k", difference, norm, difference)
    out["external jump, Delta y"] = float(np.sqrt(np.max(error / size)))
    return out


def _fields_on(currents, radius):
    """Return a potential and a rotational test field at the nodes."""
    t = np.deg2rad(np.asarray(currents["grid"].theta))
    p = np.deg2rad(np.asarray(currents["grid"].phi))
    gradient = np.stack((np.cos(2.0 * t) * np.cos(p), -np.cos(t) * np.sin(p))) / radius
    return -gradient, np.stack((-gradient[1], gradient[0]))


def ionosphere(tilt=TILT, caps=CAPS, closed=CLOSED, longitudes=32, degree=10):
    """Compare closure sheets on R_I: traced route against exact."""
    misaligned, aligned = fields(tilt)
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=6)
    basis = SHBasis(degree, degree)
    dipole = MainField(kind="dipole", epoch=2020, B0=O.BE)
    common = {"equivalent_degree": degree, "cap_count": caps, "closed_count": closed}
    common["longitude_count"] = longitudes
    traced = gap_ionosphere_currents(
        misaligned, items, O.RI, O.RM15, basis, reference_field=dipole, **common
    )
    with _untilted_items(misaligned, aligned):
        exact = gap_ionosphere_currents(aligned, items, O.RI, O.RM15, basis, **common)
    n = len(items)
    pedersen = [gap_ionospheric_load(c, 1.0, 0.0) for c in (traced, exact)]
    hall = [gap_ionospheric_load(c, 0.0, 1.0) for c in (traced, exact)]
    symmetric = [0.5 * (d + d.T) for d in pedersen]
    out = {"Pedersen work": errors(*symmetric)}
    scale = np.sqrt(np.abs(np.diag(pedersen[1])))
    out["Hall, scaled by Pedersen"] = float(
        np.max(np.abs(hall[0] - hall[1]) / np.outer(scale, scale))
    )
    forcing = []
    for currents in (traced, exact):
        potential, rotational = _fields_on(currents, O.RI)
        forcing.append(
            (
                gap_ionospheric_forcing(currents, potential),
                gap_ionospheric_forcing(currents, rotational),
            )
        )
    size = np.max(np.abs(forcing[1][0]))
    out["potential forcing"] = float(np.max(np.abs(forcing[0][0] - forcing[1][0])) / size)
    out["rotational forcing on items, traced"] = float(np.max(np.abs(forcing[0][1][:n])) / size)
    out["rotational forcing on items, exact"] = float(np.max(np.abs(forcing[1][1][:n])) / size)
    return out


def main(argv=()):
    """Run the pairing study (default), inductance or ionosphere."""
    options = dict(a.split("=") for a in argv if "=" in a)
    if "ionosphere" in argv:
        clock = time.perf_counter()
        out = ionosphere(
            tilt=float(options.get("tilt", TILT)),
            caps=int(options.get("caps", CAPS)),
            closed=int(options.get("closed", CLOSED)),
        )
        out["seconds"] = time.perf_counter() - clock
        print(json.dumps(out), flush=True)
        previous = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
        RESULTS.write_text(json.dumps({**previous, "ionosphere": out}, indent=1))
        return out
    if "inductance" in argv:
        clock = time.perf_counter()
        degree, tilt = int(options.get("degree", 10)), float(options.get("tilt", TILT))
        pieces = inductance_pieces(degree=degree, tilt=tilt)
        traced, exact, free = inductance_pair(pieces, degree=degree, tilt=tilt)
        out = compare_inductance(traced, exact, free)
        out["seconds"] = time.perf_counter() - clock
        print(json.dumps(out), flush=True)
        previous = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
        RESULTS.write_text(json.dumps({**previous, "inductance": out}, indent=1))
        return out
    reference_count = int(options.get("reference", 64))
    tilt = float(options.get("tilt", TILT))
    caps, closed = int(options.get("caps", CAPS)), int(options.get("closed", CLOSED))
    counts = tuple(int(a) for a in argv if a.isdigit()) or (16, 32)
    misaligned, aligned = fields(tilt)
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=6)
    out = {"tilt": tilt, "caps": caps, "closed": closed}
    for radius in SHELLS:
        clock = time.perf_counter()
        exact = reference_pairing(misaligned, aligned, items, radius, reference_count)
        coarse = reference_pairing(misaligned, aligned, items, radius, reference_count // 2)
        row = {
            "reference against half its longitudes": O.energy_difference(coarse - exact, exact)[
                "Jacobi-scaled"
            ]
        }
        for count in counts:
            value, share = hybrid_pairing(misaligned, items, radius, count, caps, closed)
            row[str(count)] = {
                **errors(value, exact),
                "pulled-back energy beyond order 1": float(share),
            }
        row["seconds"] = time.perf_counter() - clock
        out[f"{radius / 1e3:.0f} km"] = row
        print(f"{radius / 1e3:.0f} km: {json.dumps(row)}", flush=True)
    previous = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    RESULTS.write_text(json.dumps({**previous, "pairing": out}, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
