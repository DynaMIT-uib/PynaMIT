"""Tests for reusable ground magnetometer station-data helpers."""

import numpy as np
import pandas as pd
import pytest

from pynamit.magnetometers import (
    load_iaga2002_magnetometer_data,
    load_local_iaga2002_station_data,
    load_station_catalog,
    load_station_window,
    normalize_station_catalog,
    shift_station_datetime_index,
    station_has_complete_nonzero_components_at_times,
    station_source_time_window,
    station_window_has_nonzero_measurements,
)


def test_load_station_catalog_prefers_explicit_directory(tmp_path):
    """An explicit station directory defines the metadata source."""
    station_directory = tmp_path / "stations"
    station_directory.mkdir()
    metadata_path = station_directory / "stations_full_list.csv"
    metadata_path.write_text("IAGA,GEOLAT,GEOLON\naaa,60,190\n", encoding="utf-8")

    stations, source_path = load_station_catalog(
        tmp_path / "simulation", station_data_directory=station_directory
    )

    assert source_path == metadata_path
    assert stations["IAGA"].tolist() == ["AAA"]
    assert stations["GEOLON"].tolist() == [-170.0]


def test_load_local_station_data_applies_display_time_offset(tmp_path):
    """Station lookup and returned times share one explicit offset."""
    path = tmp_path / "aaa20200101vsec.sec"
    path.write_text(
        "\n".join(
            ["Format IAGA-2002", "DATE TIME AAAX AAAY AAAZ", "2020-01-01 23:59:58.000 1.0 2.0 3.0"]
        )
        + "\n",
        encoding="utf-8",
    )

    data = load_local_iaga2002_station_data(
        tmp_path, "AAA", "2020-01-02T00:00:03", data_time_offset_seconds=5.0
    )

    assert list(data.columns) == ["North", "East", "Down"]
    assert data.index.tolist() == [pd.Timestamp("2020-01-02T00:00:03")]
    np.testing.assert_array_equal(data.iloc[0], [1.0, 2.0, 3.0])


def test_normalize_station_catalog_uppercases_codes_and_wraps_longitude():
    """Station metadata should match notebook expectations."""
    stations = pd.DataFrame(
        {"IAGA": ["ipm", "res"], "GEOLAT": ["10.5", "-20"], "GEOLON": [190.0, -181.0]}
    )

    normalized = normalize_station_catalog(stations)

    assert normalized["IAGA"].tolist() == ["IPM", "RES"]
    np.testing.assert_allclose(normalized["GEOLAT"], np.array([10.5, -20.0]))
    np.testing.assert_allclose(normalized["GEOLON"], np.array([-170.0, 179.0]))


def test_station_time_offset_helpers_are_explicit():
    """Station time shifts should use an explicit offset."""
    index = pd.to_datetime(["2020-01-01T00:00:00", "2020-01-01T00:00:10"])

    shifted = shift_station_datetime_index(index, data_time_offset_seconds=5.0)
    source_start, source_end = station_source_time_window(
        "2020-01-01T00:00:05", "2020-01-01T00:00:15", data_time_offset_seconds=5.0
    )

    np.testing.assert_array_equal(shifted, index + pd.to_timedelta(5.0, unit="s"))
    assert source_start == pd.Timestamp("2020-01-01T00:00:00")
    assert source_end == pd.Timestamp("2020-01-01T00:00:10")


@pytest.mark.parametrize("scale", [1.0, 1e-310])
def test_station_availability_checks_require_all_nonzero_components(scale):
    """Availability checks should reject all-zero components."""
    index = pd.date_range("2020-01-01", periods=3, freq="10s")
    data = (
        pd.DataFrame(
            {"AAAX": [1.0, 2.0, 3.0], "AAAY": [4.0, 5.0, 6.0], "AAAZ": [7.0, 8.0, 9.0]},
            index=index,
        )
        * scale
    )

    assert station_window_has_nonzero_measurements(
        data, "AAA", index[0], index[-1], data_time_offset_seconds=0.0
    )
    assert station_has_complete_nonzero_components_at_times(data, "AAA", [index[1]])

    data["AAAY"] = 0.0
    assert not station_window_has_nonzero_measurements(data, "AAA", index[0], index[-1])
    assert not station_has_complete_nonzero_components_at_times(data, "AAA", [index[1]])


def test_load_iaga2002_magnetometer_data_converts_dhz_to_xyz(tmp_path):
    """IAGA2002 DHZ data should be converted to standardized XYZ."""
    path = tmp_path / "aaa20200101vsec.sec"
    path.write_text(
        "\n".join(
            [
                "Format IAGA-2002",
                "DATE TIME AAAD AAAH AAAZ",
                "2020-01-01 00:00:00.000 60.0 1000.0 5.0",
                "2020-01-01 00:00:01.000 0.0 99999.0 6.0",
            ]
        )
        + "\n"
    )

    data = load_iaga2002_magnetometer_data(path, "AAA")

    assert list(data.columns) == ["AAAX", "AAAY", "AAAZ"]
    assert data.index[0] == pd.Timestamp("2020-01-01T00:00:00")
    np.testing.assert_allclose(data["AAAX"].iloc[0], 1000.0 * np.cos(np.deg2rad(1.0)))
    np.testing.assert_allclose(data["AAAY"].iloc[0], 1000.0 * np.sin(np.deg2rad(1.0)))
    assert np.isnan(data["AAAX"].iloc[1])


@pytest.mark.parametrize("base", [54000, 162000])
def test_iaga_angles_and_declination_offset(tmp_path, base):
    """Combine angular samples with the separate DECBAS convention."""
    file = tmp_path / "aaa20111024vsec.sec"
    file.write_text(
        f" Format IAGA-2002 |\n # DECBAS {base} (tenths of minutes East) |\n"
        "DATE TIME AAAH AAAD AAAI\n"
        "2011-10-24 18:01:00.000 10000 0 2700\n"
        "2011-10-24 18:01:01.000 10000 -60 0\n"
    )
    xyz = load_iaga2002_magnetometer_data(file, "AAA")
    sign = 1 if base == 54000 else -1
    np.testing.assert_allclose(xyz.iloc[0], [0, sign * 10000, 10000], atol=1e-10)
    xy = np.exp(1j * np.deg2rad(base / 600 - 1)) * 10000
    np.testing.assert_allclose(xyz.iloc[1], [xy.real, xy.imag, 0], atol=1e-10)


@pytest.mark.parametrize("download", [False, True])
def test_shifted_station_days_and_derivative_at_midnight(tmp_path, download):
    """Test a midnight derivative on both plotting paths."""
    from pynamit.results.magnetic_signals import station_signal_at_times

    for date, samples in [
        ("20200101", ["2020-01-01 23:59:59 1 0 0"]),
        ("20200102", ["2020-01-02 00:00:00 2 0 0", "2020-01-02 00:00:01 5 0 0"]),
    ]:
        path = tmp_path / f"aaa{date}vsec.sec"
        path.write_text("\n".join(["DATE TIME AAAX AAAY AAAZ", *samples]) + "\n")
    times = pd.date_range("2020-01-02 00:00:04", periods=3, freq="s")
    measured = load_station_window(
        tmp_path, "AAA", times[0], times[-1], data_time_offset_seconds=5, download=download
    )
    np.testing.assert_array_equal(measured.index, times)
    np.testing.assert_allclose(station_signal_at_times(measured, times[1:2], quantity="dbdt"), [2])


def test_missing_station_samples_are_not_interpolated(tmp_path):
    """Retain flags and gaps in a one-second variation record."""
    from pynamit.results.magnetic_signals import station_signal_at_times

    path = tmp_path / "aaa20200101vsec.sec"
    path.write_text(
        "DATE TIME AAAX AAAY AAAZ\n"
        "2020-01-01 00:00:00 3 4 12\n"
        "2020-01-01 00:00:01 3 4 99999\n"
        "2020-01-01 00:00:03 3 4 12\n"
    )
    times = pd.date_range("2020-01-01", periods=4, freq="s")
    measured = load_station_window(tmp_path, "aaa", times[0], times[-1])
    expected = [13, np.nan, np.nan, 13]
    np.testing.assert_allclose(
        station_signal_at_times(measured, times, component="Magnitude"), expected
    )
    np.testing.assert_allclose(station_signal_at_times(measured, times), [3, 3, np.nan, 3])
    assert np.isnan(station_signal_at_times(measured, times[1:2], quantity="dbdt")).all()
    raw = load_iaga2002_magnetometer_data(path, "aaa")
    assert not station_has_complete_nonzero_components_at_times(raw, "AAA", times)


@pytest.mark.parametrize("component", ["Magnitude", "AbsNorth", "AbsEast", "AbsDown"])
def test_compare_signed_components_before_taking_lengths(component):
    """A reversing vector passes through zero between samples."""
    from pynamit.results.magnetic_signals import ground_signal_at_times, station_signal_at_times

    times = pd.date_range("2020-01-01", periods=2, freq="2s")
    target = times[:1] + pd.Timedelta(seconds=1)
    data = pd.DataFrame({"North": [3, -3], "East": [4, -4], "Down": [12, -12]}, index=times)
    radial = -data.Down.to_numpy()[None] * 1e-9
    tangential = np.stack((-data.North, data.East))[:, None] * 1e-9
    model = ground_signal_at_times(component, radial, tangential, times, target)
    measured = station_signal_at_times(data, target, component=component)
    np.testing.assert_allclose(model[0], measured, atol=1e-14)
    np.testing.assert_allclose(measured, [0], atol=1e-14)


def test_variations_use_the_same_times_per_site_and_component():
    """A missing sample excludes that time from every displayed mean."""
    from pynamit.results.magnetic_signals import field_variations

    observed = np.array([[900, 1000, 1004, np.nan], [30000, np.nan, 30004, 30002]])
    dynamic = np.array([[np.nan, -3, 1, 2000], [np.nan, 1000, 30, 28]])
    equilibrium = dynamic + 17
    original = observed.copy()
    signals = [observed, dynamic, equilibrium]
    for values in field_variations(signals, "North"):
        np.testing.assert_allclose(values, [[np.nan, -2, 2, np.nan], [np.nan, np.nan, 1, -1]])
    for values in field_variations(signals, "AbsNorth"):
        np.testing.assert_allclose(values, [[np.nan, 2, 2, np.nan], [np.nan, np.nan, 1, 1]])
    np.testing.assert_array_equal(observed, original)


def test_vector_variations_require_two_complete_common_samples():
    """Subtract vector backgrounds before taking a length."""
    from pynamit.results.magnetic_signals import field_variations

    field = np.array(
        [[[3.0, 0, -3], [4, 5, 6]], [[4, 2, -4], [1, 1, 1]], [[12, 3, -12], [1, 2, 3]]]
    )
    measured = field + np.array([23000, 860, 41000])[:, None, None]
    measured[1, 0, 1] = np.nan
    measured[0, 1, 0] = np.nan
    field[2, 1, 1] = np.nan
    for values in field_variations([measured, field], "Magnitude"):
        np.testing.assert_allclose(values, [[13, np.nan, 13], [np.nan, np.nan, np.nan]])
