"""Native GAMERA shell reading: saved times, MPI layout and SI units."""

from itertools import product

import h5py
import numpy as np
import pytest
from scripts.tools.check_gamera_faraday import (
    read_boundary_flux_rate,
    read_coupling_electric_field,
)

from pynamit.workflows.mage.gamera import GameraBoundaryReader
from pynamit.workflows.mage.plasma import (
    read_gamera_run_metadata,
    read_plasma_boundary,
    write_plasma_boundary,
)

RUN_LOG = """
KAIJU/GAMERA/physics/doBoris : T
KAIJU/GAMERA/physics/Ca : 10.0
KAIJU/GAMERA/multifluid/doMF : F
KAIJU/GAMERA/prob/doCorot : T
KAIJU/GAMERA/ibc/doIonPush : T
KAIJU/GAMERA/ibc/nIonP : 1
x0 [m] = 200000.0
v0 [m/s] = 100000.0
P0 [nPa] = 0.0167
B0 [nT] = 4.581030371715
"""


def test_run_metadata_uses_recorded_density_and_boris_normalization(tmp_path):
    """The original normalization, not modern constants, sets rho."""
    path = tmp_path / "run.out"
    path.write_text(RUN_LOG)
    metadata = read_gamera_run_metadata(path)
    assert metadata["mass_per_number_kg"] == pytest.approx(1.67e-27)
    assert metadata["magnetic_scale_T"] == pytest.approx(4.581030371715e-9, rel=1e-12, abs=0)
    assert metadata["boris_speed_m_s"] == 1e6
    assert metadata["corotation"] is True
    assert metadata["ionosphere_velocity_push"] is True
    assert metadata["ionosphere_velocity_push_cells"] == 1
    path.write_text(RUN_LOG.replace("doBoris : T", "doBoris : F"))
    physical = read_gamera_run_metadata(path)
    assert physical["boris_correction"] is False
    assert "boris_speed_m_s" not in physical


@pytest.mark.parametrize(
    "text, message",
    [
        (RUN_LOG.replace("P0 [nPa] = 0.0167", ""), "pressure_scale"),
        (RUN_LOG.replace("B0 [nT] = 4.581030371715", ""), "magnetic_scale"),
        (RUN_LOG + "\nP0 [nPa] = 0.03\n", "consistent"),
        (RUN_LOG.replace("Ca : 10.0", "Ca : -1.0"), "Boris speed"),
        (RUN_LOG.replace("doMF : F", "doMF : T"), "single-fluid"),
    ],
)
def test_run_metadata_does_not_guess_missing_or_conflicting_physics(tmp_path, text, message):
    """Missing run conventions must not silently change the waves."""
    path = tmp_path / "run.out"
    path.write_text(text)
    with pytest.raises((ValueError, NotImplementedError), match=message):
        read_gamera_run_metadata(path)


def test_prepared_plasma_retains_initial_state_units_and_native_shells(gamera_history, tmp_path):
    """Retain original samples and field references."""
    log = tmp_path / "run.out"
    log.write_text(RUN_LOG)
    path = tmp_path / "forcing.h5"
    with GameraBoundaryReader(gamera_history, "test", radial_indices=(0, 1)) as reader:
        initial = reader.read(17)
        with h5py.File(path, "w") as output:
            write_plasma_boundary(
                output.create_group("plasma_boundary"),
                reader,
                read_gamera_run_metadata(log),
                compression="lzf",
            )
            assert output["plasma_boundary/B"].chunks == (1, 3, 2, 6, 8)
        sample = read_plasma_boundary(path)
        np.testing.assert_array_equal(sample["B"], initial["B"])
        np.testing.assert_array_equal(sample["B0"], reader.B0)
        np.testing.assert_array_equal(sample["velocity"], initial["velocity"])
        np.testing.assert_allclose(sample["mass_density"], initial["number_density"] * 1.67e-27)
        np.testing.assert_array_equal(sample["position"], reader.position_m)
        np.testing.assert_array_equal(sample["radial_indices"], [0, 1])
        assert sample["source_step"] == 17
        assert sample["source_time_seconds"] == 60.125
        assert sample["source_mjd"] == reader.mjd[0]
        assert sample["metadata"]["coordinate_system"] == "SM"
        later = read_plasma_boundary(path, index=1)
        assert later["source_time_seconds"] - sample["source_time_seconds"] == 10.125
        assert (later["time"] - sample["time"]).total_seconds() == pytest.approx(10.125, abs=1e-6)
        np.testing.assert_allclose(later["B"] - sample["B"], 1e-9, rtol=1e-12)

        metadata = read_gamera_run_metadata(log)
        metadata["length_scale_m"] *= 2
        with h5py.File(tmp_path / "bad.h5", "w") as output:
            with pytest.raises(ValueError, match="normalizations disagree"):
                write_plasma_boundary(output.create_group("plasma_boundary"), reader, metadata)

    with h5py.File(path, "r+") as output:
        output["plasma_boundary/velocity"].attrs["units"] = "km/s"
    with pytest.raises(ValueError, match="velocity in m s-1"):
        read_plasma_boundary(path)


@pytest.mark.parametrize("steps", [[17.9], [18, 17], [17, 19], [17, 30]])
def test_plasma_writer_requires_saved_integer_steps(gamera_history, tmp_path, steps):
    """Do not truncate identifiers or invent missing snapshots."""
    log = tmp_path / "run.out"
    log.write_text(RUN_LOG)
    with GameraBoundaryReader(gamera_history, "test") as reader:
        with h5py.File(tmp_path / "forcing.h5", "w") as output:
            with pytest.raises(ValueError, match="source step identifiers"):
                write_plasma_boundary(
                    output.create_group("plasma_boundary"),
                    reader,
                    read_gamera_run_metadata(log),
                    steps=steps,
                )


@pytest.fixture
def gamera_history(tmp_path):
    """Noncubic blocks with identifiable global cell indices."""
    ni, nj, nk = 2, 3, 4
    for i, j, k in product(range(2), repeat=3):
        path = tmp_path / f"test_0002_0002_0002_{i:04d}_{j:04d}_{k:04d}.gam.h5"
        with h5py.File(path, "w") as file:
            file.attrs.update(UnitsID="EARTH", timeID="s", tScl=2.0, MagM0=-30_000.0)
            vi, vj, vk = np.meshgrid(
                np.arange(ni + 1) + i * ni,
                np.arange(nj + 1) + j * nj,
                np.arange(nk + 1) + k * nk,
                indexing="ij",
            )
            for name, values in zip("XYZ", (2 + vi, 1 + 0.1 * vj, 0.5 + 0.2 * vk), strict=True):
                file.create_dataset(name, data=values.T).attrs["Units"] = "CODE"
            ci, cj, ck = np.meshgrid(
                np.arange(ni) + i * ni,
                np.arange(nj) + j * nj,
                np.arange(nk) + k * nk,
                indexing="ij",
            )
            cell_id = ci + 10 * cj + 100 * ck
            for component, name in enumerate(("Bx0", "By0", "Bz0")):
                file.create_dataset(name, data=(cell_id + 1000 * component).T).attrs["Units"] = (
                    "nT"
                )
            # Retain the nonzero first step and nonuniform cadence.
            for step, seconds in ((17, 60.125), (18, 70.25), (20, 90.0)):
                group = file.create_group(f"Step#{step}")
                group.attrs.update(MJD=55_000 + seconds / 86_400, time=seconds, hasGhosts=0)
                for component, name in enumerate(("Bx", "By", "Bz", "Vx", "Vy", "Vz", "D")):
                    dataset = group.create_dataset(
                        name, data=(cell_id + 1000 * component + step).T
                    )
                    dataset.attrs["Units"] = (
                        "nT" if component < 3 else "km/s" if component < 6 else "#/cc"
                    )
    return tmp_path


def test_reader_assembles_native_sm_components_and_radial_cells(gamera_history):
    """Transpose HDF5 (k,j,i) across every partition direction."""
    with GameraBoundaryReader(gamera_history, "test", radial_indices=(3, 0, 1)) as reader:
        sample = reader.read(17)
        np.testing.assert_array_equal(reader.steps, [17, 18, 20])
        np.testing.assert_array_equal(reader.time_seconds, [60.125, 70.25, 90.0])
        np.testing.assert_array_equal(reader.mjd, 55_000 + reader.time_seconds / 86_400)
        assert reader.shape == (3, 6, 8)
        assert reader.length_scale_m == 2e5
        assert reader.mag_m0_nT == -30_000.0
        i, j, k = np.meshgrid([3, 0, 1], np.arange(6), np.arange(8), indexing="ij")
        cell_id = i + 10 * j + 100 * k
        for component in range(3):
            np.testing.assert_allclose(reader.B0[component], (cell_id + 1000 * component) * 1e-9)
            np.testing.assert_allclose(
                sample["B"][component], (cell_id + 1000 * component + 17) * 1e-9
            )
            np.testing.assert_array_equal(
                sample["velocity"][component], (cell_id + 1000 * (component + 3) + 17) * 1e3
            )
        np.testing.assert_array_equal(sample["number_density"], (cell_id + 6017) * 1e6)
        expected_position = np.stack((2.5 + i, 1 + 0.1 * (j + 0.5), 0.5 + 0.2 * (k + 0.5))) * 2e5
        np.testing.assert_allclose(reader.position_m, expected_position, rtol=2e-14)
        for face in (0, 1):
            radii = [
                np.sqrt(
                    (2 + i + face) ** 2 + (1 + 0.1 * (j + dj)) ** 2 + (0.5 + 0.2 * (k + dk)) ** 2
                )
                for dj, dk in product((0, 1), repeat=2)
            ]
            np.testing.assert_allclose(
                reader.radial_face_radius_m[face], np.mean(radii, axis=0) * 2e5
            )
        assert np.all(reader.solid_angle > 0)
        later = reader.read(20)
        np.testing.assert_allclose(later["B"] - sample["B"], 3e-9, rtol=1e-12)
        file_ids = [entry[0].id for entry in reader._shells]
    assert not any(file_id.valid for file_id in file_ids)
    with pytest.raises(RuntimeError, match="open context manager"):
        reader.read(17)


def test_reader_loads_only_selected_radial_slices(gamera_history, monkeypatch):
    """Shell access never loads volume-sized fields or coordinates."""
    reads = []
    getitem = h5py.Dataset.__getitem__

    def record_read(dataset, index):
        reads.append((dataset.name, index))
        return getitem(dataset, index)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record_read)
    with GameraBoundaryReader(gamera_history, "test", radial_indices=(1,)) as reader:
        reader.read(17)
    assert reads
    for name, index in reads:
        assert index[:2] == (slice(None), slice(None))
        if name in ("/X", "/Y", "/Z"):
            assert index[2] == slice(1, 3)
        else:
            assert index[2] == 1


@pytest.mark.parametrize("radial_order", [0, 1, 2])
def test_inner_magnetic_trace_extrapolates_the_perturbation_not_the_dipole(
    gamera_history, radial_order
):
    """Recover a radial polynomial from reordered shells."""
    with GameraBoundaryReader(gamera_history, "test", radial_indices=(2, 0, 1)) as reader:
        radius = np.linalg.norm(reader.position_m, axis=0) / reader.length_scale_m
        target = reader.radial_face_radius_m[0, 1] / reader.length_scale_m
        expected = np.stack([((c + 1) * target**radial_order + c) * 1e-9 for c in range(3)])
        values = np.stack([((c + 1) * radius**radial_order + c) * 1e-9 for c in range(3)])
        shells = [(entry[0].filename, *entry[1:]) for entry in reader._shells]
    for path, index, shell, jslice, kslice in shells:
        with h5py.File(path, "r+") as file:
            for c, (name, background) in enumerate(
                zip(("Bx", "By", "Bz"), ("Bx0", "By0", "Bz0"), strict=True)
            ):
                dataset = file[f"Step#17/{name}"]
                if dataset.dtype.kind in "iu":
                    data = dataset[...].astype(float)
                    del file[f"Step#17/{name}"]
                    file.create_dataset(f"Step#17/{name}", data=data).attrs["Units"] = "nT"
                file[f"Step#17/{name}"][:, :, index] = (
                    file[background][:, :, index] + values[c, shell, jslice, kslice].T * 1e9
                )
    with GameraBoundaryReader(gamera_history, "test", radial_indices=(2, 0, 1)) as reader:
        actual = reader.reconstruct_inner_magnetic_field(17, radial_order=radial_order)
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=1e-20)
        np.testing.assert_allclose(
            np.linalg.norm(reader.radial_face_position_m, axis=0),
            reader.radial_face_radius_m,
            rtol=3e-15,
        )
        assert np.all(reader.radial_face_solid_angle > 0)
        with pytest.raises(ValueError, match="include radial cells"):
            reader.reconstruct_inner_magnetic_field(17, radial_order=3)


def test_coupling_electric_field_matches_native_cells_times_and_units(gamera_history, tmp_path):
    """Locate the coupling shell by geometry, not a fixed index."""
    with GameraBoundaryReader(gamera_history, "test") as reader:
        with h5py.File(tmp_path / "coupling.h5", "w") as source:
            i, j, k = np.meshgrid(np.arange(-1, 3), np.arange(7), np.arange(9), indexing="ij")
            for name, values in zip("XYZ", (2.0 + i, 1 + 0.1 * j, 0.5 + 0.2 * k), strict=True):
                source.create_dataset(name, data=values.T).attrs["Units"] = "CODE"
            group = source.create_group("Step#17")
            group.attrs.update(time=reader.time_seconds[0], MJD=reader.mjd[0])
            i, j, k = np.meshgrid(np.arange(3), np.arange(6), np.arange(8), indexing="ij")
            values = i + 10 * j + 100 * k
            for component, name in enumerate(("Ex", "Ey", "Ez")):
                group.create_dataset(name, data=(values + 1000 * component).T).attrs["Units"] = (
                    "CODE"
                )
            E = read_coupling_electric_field(reader, source, 17, 2e-3)
            expected = np.stack([values[1] + 1000 * c for c in range(3)]).reshape(3, -1) * 2e-3
            np.testing.assert_array_equal(E, expected)

            group.attrs["time"] += 1e-3
            with pytest.raises(ValueError, match="matching time"):
                read_coupling_electric_field(reader, source, 17, 2e-3)
            group.attrs["time"] = reader.time_seconds[0]
            group["Ex"].attrs["Units"] = "mV/m"
            with pytest.raises(ValueError, match="CODE units"):
                read_coupling_electric_field(reader, source, 17, 2e-3)
            group["Ex"].attrs["Units"] = "CODE"
            source["X"][:] += 0.05
            with pytest.raises(ValueError, match="same native cell vertices"):
                read_coupling_electric_field(reader, source, 17, 2e-3)


def test_boundary_flux_rate_uses_faces_and_adjacent_restart_times(gamera_history):
    """Use boundary flux and t-ot, not cell B or output cadence."""
    magnetic_scale, field, rate = 4e-9, -7e-9, 2e-9
    with GameraBoundaryReader(gamera_history, "test") as reader:
        for history, _, _, _, _ in reader._shells:
            path = history.filename.removesuffix(".gam.h5") + ".gam.Res.00036.h5"
            with h5py.File(path, "w") as source:
                source.attrs.update(t=100.0, ot=98.75, dt=999.0)
                for name in "XYZ":
                    source.create_dataset(
                        name, data=np.pad(history[name][...], 1, mode="edge")
                    ).attrs["Units"] = "CODE"
                # These manufactured faces lie in the y-z plane.
                area = 0.1 * 0.2
                flux = np.full((3, *history["X"].shape), 999.0)
                flux[0, :-1, :-1, 0] = field * area / magnetic_scale
                source.create_dataset("magFlux", data=flux).attrs["Units"] = "CODE"
                flux[0, :-1, :-1, 0] -= rate * 2.5 * area / magnetic_scale
                source.create_dataset("omagFlux", data=flux).attrs["Units"] = "CODE"
        result = read_boundary_flux_rate(reader, 36, magnetic_scale)
        assert result["time"] == 200.0
        assert result["dt"] == 2.5
        assert result["perturbation_rms"] == pytest.approx(abs(field), rel=1e-13, abs=0)
        assert result["rate_rms"] == pytest.approx(rate, rel=1e-13, abs=0)
        assert result["rate_max"] == pytest.approx(rate, rel=1e-13, abs=0)
        with h5py.File(path, "r+") as source:
            source.attrs["ot"] = 99.0
        with pytest.raises(ValueError, match="different internal times"):
            read_boundary_flux_rate(reader, 36, magnetic_scale)


@pytest.mark.parametrize("attribute", ["MJD", "time"])
def test_reader_rejects_mpi_time_mismatch(gamera_history, attribute):
    """Reject asynchronous samples, including unselected blocks."""
    path = gamera_history / "test_0002_0002_0002_0001_0001_0001.gam.h5"
    with h5py.File(path, "r+") as file:
        file["Step#18"].attrs[attribute] += 0.1
    with pytest.raises(ValueError, match="disagree on time"):
        with GameraBoundaryReader(gamera_history, "test"):
            pass


def test_reader_rejects_missing_partition(gamera_history):
    """A missing rank must not leave zeros in assembled fields."""
    path = gamera_history / "test_0002_0002_0002_0001_0001_0001.gam.h5"
    path.rename(path.with_suffix(".incomplete"))
    with pytest.raises(ValueError, match="complete MPI partition"):
        with GameraBoundaryReader(gamera_history, "test"):
            pass


@pytest.mark.parametrize(("dataset", "units"), [("D", "kg/m3"), ("Vx", "CODE"), ("Bx", "T")])
def test_reader_checks_each_requested_frame_units(gamera_history, dataset, units):
    """Validate units at each file read, not only in the first frame."""
    path = gamera_history / "test_0002_0002_0002_0000_0001_0001.gam.h5"
    with h5py.File(path, "r+") as file:
        file[f"Step#20/{dataset}"].attrs["Units"] = units
    with GameraBoundaryReader(gamera_history, "test") as reader:
        reader.read(17)
        with pytest.raises(ValueError, match="must use"):
            reader.read(20)


@pytest.mark.parametrize("indices", [(), (-1,), (0, 0), (0.5,), (True,), ((0,),)])
def test_reader_rejects_invalid_radial_indices(gamera_history, indices):
    """Shells are a nonempty list of distinct integer cell indices."""
    with pytest.raises(ValueError, match="radial_indices"):
        GameraBoundaryReader(gamera_history, "test", radial_indices=indices)


def test_reader_rejects_unsaved_step_and_out_of_range_shell(gamera_history):
    """Do not guess step indices or extrapolate missing radial cells."""
    with GameraBoundaryReader(gamera_history, "test") as reader:
        with pytest.raises(ValueError, match="not in the GAMERA saved history"):
            reader.read(0)
    with pytest.raises(ValueError, match="radial cell count"):
        with GameraBoundaryReader(gamera_history, "test", radial_indices=(4,)):
            pass
