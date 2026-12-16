"""Ground magnetic curve-map and time-series figure renderers."""

from __future__ import annotations

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from pynamit.coordinates import local_time_hours_to_longitude
from pynamit.magnetometers import load_station_catalog, load_station_window
from pynamit.plotting.figure_settings import GROUND_QUANTITY_OPTIONS, as_figure_settings
from pynamit.plotting.map_coordinates import (
    MapCoordinateContext,
    geographic_local_time_mask,
    local_time_window_extent,
    wrap_longitudes,
)
from pynamit.plotting.map_curves import (
    build_even_global_sites,
    curve_site_group_zorders,
    draw_curve_scale_inset,
    draw_timeseries_curve_map,
    reference_aligned_curve_centers,
    split_wrapped_curve,
)
from pynamit.plotting.plot_data import get_plot_data
from pynamit.results.magnetic_signals import (
    field_variations,
    ground_signal_at_times,
    station_signal_at_times,
)
from pynamit.results.time_series import median_cadence_seconds


class GroundFigureRenderer:
    """Render ground magnetic figures."""

    def __init__(self, settings, plot_data=None):
        self.settings = as_figure_settings(settings)
        self.plot_data = get_plot_data(self.settings) if plot_data is None else plot_data
        self._station_catalog_cache = None

    @property
    def _time_index(self):
        """Saved simulation time index."""
        return self.plot_data.time_index

    def render_curve_map(self):
        """Render a ground magnetic time-curve map."""
        target_times = self._ground_plot_times()
        source_times = self._time_index + self._simulation_offset
        dbdt_cadence_seconds = median_cadence_seconds(source_times)
        elapsed = target_times - target_times[0]
        normalized_time = (
            elapsed / elapsed[-1] if elapsed[-1] > pd.Timedelta(0) else np.zeros(len(elapsed))
        )
        lon, lat, station_labels, measured_values = self._curve_sites_and_measurements(
            target_times, dbdt_cadence_seconds=dbdt_cadence_seconds
        )
        if lon.size == 0:
            raise ValueError(
                "No ground curve sites remain after station-data, latitude, "
                "and local-time filtering."
            )

        ground_fields = self.plot_data.ground_magnetic_fields(lat, lon)
        layers = self._curve_layers(
            ground_fields,
            self.settings.ground_component,
            source_times,
            target_times,
            dbdt_cadence_seconds,
            measured_values,
        )
        if not layers:
            raise ValueError("Enable at least one model series for the ground curve map.")

        curve_width_deg = 10.0 * float(self.settings.curve_time_width_scale)
        curve_height_deg = 4.0
        low_latitude_scale = float(self.settings.low_latitude_scale)
        low_latitude_cutoff = float(self.settings.min_abs_dip_latitude)
        low_latitude_values = self._site_magnetic_latitude(lat, lon)
        site_curve_scale = np.where(
            np.abs(low_latitude_values) < low_latitude_cutoff, low_latitude_scale, 1.0
        )
        value_scale, display_scale = (
            (0.5 * float(self.settings.curve_scale_value), float(self.settings.curve_scale_value))
            if self.settings.curve_scale_mode == "manual"
            else self._ground_value_scale(layers, fallback=self.settings.curve_scale_value)
        )
        signal_label = GROUND_QUANTITY_OPTIONS[self.settings.ground_quantity]
        unit = "nT/s" if self.settings.ground_quantity == "dbdt" else "nT"
        reference_line = self._ground_reference_line(target_times, display_scale)
        curve_center_lon, curve_center_lat = reference_aligned_curve_centers(
            lon,
            lat,
            normalized_time,
            layers,
            curve_width_deg=curve_width_deg,
            curve_height_deg=curve_height_deg,
            value_scale=value_scale,
            site_curve_scale=site_curve_scale,
            reference_line=reference_line,
        )

        fig = plt.figure(figsize=(13, 7), constrained_layout=True)
        fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08, hspace=0.02, wspace=0.02)
        central_longitude = float(
            np.asarray(local_time_hours_to_longitude(12.0, target_times[0])).reshape(-1)[0]
        )
        display_projection = ccrs.PlateCarree(central_longitude=central_longitude)
        data_projection = ccrs.PlateCarree()
        axis = fig.add_subplot(111, projection=display_projection)
        selection_extent = local_time_window_extent(
            lat_window=(self.settings.geo_lat_min, self.settings.geo_lat_max),
            local_time_window=(self.settings.local_time_min, self.settings.local_time_max),
            reference_time=target_times[0],
            central_longitude=central_longitude,
        )
        map_extent = selection_extent if self.settings.zoom_window else None
        if map_extent is None:
            axis.set_global()
        else:
            axis.set_extent(map_extent, crs=data_projection)
        self._style_ground_map_axis(axis, data_projection, target_times[0])
        show_low_latitude_guides = (
            self.settings.show_dip_equator_curve or self.settings.show_low_latitude_curve
        )
        low_latitude_legend_handles = []
        if show_low_latitude_guides:
            low_latitude_legend_handles = self._draw_low_latitude_curves(
                axis, data_projection, central_longitude
            )
        conductance_legend_handles = self._draw_conductance_overlays(
            axis, data_projection, target_times[0]
        )
        if selection_extent is not None and not self.settings.zoom_window:
            self._draw_zoom_window_lines(
                axis, data_projection, selection_extent, central_longitude
            )

        if station_labels and self.settings.show_station_labels:
            self._draw_curve_labels(
                axis,
                station_labels,
                curve_center_lon,
                curve_center_lat,
                layers,
                curve_width_deg=curve_width_deg,
                curve_height_deg=curve_height_deg,
                site_curve_scale=site_curve_scale,
                value_scale=value_scale,
                scale_display_value=display_scale,
                central_longitude=central_longitude,
                data_projection=data_projection,
            )

        draw_timeseries_curve_map(
            axis,
            site_lon=lon,
            site_lat=lat,
            normalized_time=normalized_time,
            layers=layers,
            curve_width_deg=curve_width_deg,
            curve_height_deg=curve_height_deg,
            value_scale=value_scale,
            central_longitude=central_longitude,
            site_curve_scale=site_curve_scale,
            reference_line=reference_line,
            curve_center_lon=curve_center_lon,
            curve_center_lat=curve_center_lat,
            extra_legend_handles=conductance_legend_handles + low_latitude_legend_handles,
            legend_kwargs={"loc": "lower right", "framealpha": 0.92, "fontsize": 9},
            reference_color="#0072B2",
            reference_linewidth=1.5,
            reference_linestyle=(0, (1, 1)),
        )
        draw_curve_scale_inset(
            axis,
            curve_width_deg=curve_width_deg,
            curve_height_deg=curve_height_deg,
            value_scale=value_scale,
            scale_display_value=display_scale,
            scale_annotation=self._scale_label(display_scale, unit),
            duration_annotation=self._duration_label(target_times),
            map_extent=map_extent,
            low_lat_scale_annotation=(
                rf"$|\lambda_\mathrm{{m}}| < {low_latitude_cutoff:g}^\circ$ x "
                f"{low_latitude_scale:g}"
                if (low_latitude_cutoff > 0.0 and abs(low_latitude_scale - 1.0) > 1e-12)
                else ""
            ),
        )
        title = (
            f"Ground {signal_label} Curve Map: {self.settings.ground_component}; "
            f"{target_times[0].strftime('%H:%M:%S')} to "
            f"{target_times[-1].strftime('%H:%M:%S')}; "
            f"scale {display_scale:g} {unit}"
        )
        fig.suptitle(title, fontsize=15)
        return fig

    def render_timeseries(self):
        """Render selected-station ground magnetic time series."""
        stations, _ = self._station_catalog()
        station_code = str(self.settings.ground_station).upper()
        rows = stations[stations["IAGA"] == station_code]
        if rows.empty:
            raise ValueError(f"Unknown station {station_code!r}.")
        station = rows.iloc[0]
        ground_fields = self.plot_data.ground_magnetic_fields(
            [station["GEOLAT"]], [station["GEOLON"]]
        )
        source_times = self._time_index + self._simulation_offset
        dbdt_cadence_seconds = median_cadence_seconds(source_times)
        target_times = self._ground_plot_times()
        measured = None
        if self.settings.include_station_data:
            measured = self._station_window(
                station_code, target_times, dbdt_cadence_seconds, download=True
            )

        components = ["North", "East", "Down"]
        fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
        x_start = target_times[0]
        x_end = target_times[-1]
        reference_time = self._reference_time(target_times)
        for axis, component in zip(axes, components, strict=True):
            values = None
            if measured is not None:
                values = station_signal_at_times(
                    measured, target_times, **self._sampling(component, dbdt_cadence_seconds)
                )
                values = values[None, :]
            layers = self._curve_layers(
                ground_fields, component, source_times, target_times, dbdt_cadence_seconds, values
            )
            for layer in layers:
                axis.plot(
                    target_times,
                    layer["values"][0],
                    color=layer["color"],
                    linestyle=layer.get("linestyle", "-"),
                    label=layer["label"],
                )
            if reference_time is not None:
                axis.axvline(reference_time, color="#0072B2", linestyle=(0, (1, 1)), zorder=20)
            axis.set_xlim(x_start, x_end)
            axis.set_ylabel("nT/s" if self.settings.ground_quantity == "dbdt" else "nT")
            axis.set_title(component)
            axis.grid(True, linestyle="--", alpha=0.5)
            axis.legend(loc="best")
        dates = str(x_start.date())
        if x_start.date() != x_end.date():
            dates += f" to {x_end.date()}"
        axes[-1].set_xlabel(f"UTC on {dates}")
        fig.suptitle(
            f"Ground {GROUND_QUANTITY_OPTIONS[self.settings.ground_quantity]} at {station_code}",
            fontsize=14,
        )
        return fig

    @property
    def _simulation_offset(self):
        """Display time minus the time of the simulation sample."""
        return pd.to_timedelta(self.settings.simulation_time_offset_seconds, unit="s")

    def _station_window(self, station, times, cadence, *, download=False):
        """Include both derivative endpoints in the station lookup."""
        _, catalog_path = self._station_catalog()
        half_window = pd.Timedelta(0)
        if self.settings.ground_quantity == "dbdt":
            half_window = pd.to_timedelta(self.settings.dbdt_window_points * cadence, unit="s")
        return load_station_window(
            catalog_path.parent,
            station,
            times[0] - half_window,
            times[-1] + half_window,
            data_time_offset_seconds=self.settings.data_time_offset_seconds,
            download=download,
        )

    def _target_times(self):
        """Return the selected target time interval."""
        start, end = [int(value) for value in self.settings.time_range]
        start = max(0, min(start, self.plot_data.n_time - 1))
        end = max(start, min(end, self.plot_data.n_time - 1))
        if end == start:
            end = min(
                self.plot_data.n_time - 1, start + min(60, max(self.plot_data.n_time - 1, 1))
            )
        return self._time_index[start : end + 1]

    def _ground_plot_times(self):
        """Return ground-plot times with 1 s station resolution."""
        selected = self._target_times()
        if not self.settings.include_station_data or len(selected) < 2:
            return selected
        start = pd.Timestamp(selected[0]).ceil("1s")
        end = pd.Timestamp(selected[-1]).floor("1s")
        if end < start:
            return selected
        return pd.date_range(start, end, freq="1s")

    def _curve_sites_and_measurements(self, target_times, *, dbdt_cadence_seconds=None):
        """Return curve-map sites and measured values."""
        station_labels = []
        measured_values = None
        if self.settings.include_station_data:
            station_sites = self._ground_curve_station_sites(target_times)
            station_lon = station_sites["GEOLON"].to_numpy(dtype=float)
            station_lat = station_sites["GEOLAT"].to_numpy(dtype=float)
            candidate_labels = station_sites["IAGA"].astype(str).to_list()
            lon_values = []
            lat_values = []
            measured_rows = []
            sampling = self._sampling(self.settings.ground_component, dbdt_cadence_seconds)
            minimum_samples = 2 if self.settings.ground_quantity == "variation" else 1
            for station_code, site_lon, site_lat in zip(
                candidate_labels, station_lon, station_lat, strict=True
            ):
                measured = self._station_window(station_code, target_times, dbdt_cadence_seconds)
                if measured is None:
                    continue
                station_values = station_signal_at_times(measured, target_times, **sampling)
                complete = np.isfinite(station_values)
                if sampling["component"] is None:
                    complete = complete.all(axis=0)
                if np.count_nonzero(complete) >= minimum_samples:
                    station_labels.append(station_code)
                    lon_values.append(site_lon)
                    lat_values.append(site_lat)
                    measured_rows.append(station_values)
            lon = np.asarray(lon_values, dtype=float)
            lat = np.asarray(lat_values, dtype=float)
            measured_values = np.stack(measured_rows, axis=-2) if measured_rows else None
            return lon, lat, station_labels, measured_values

        lon, lat = build_even_global_sites(
            min_lat=-75.0,
            max_lat=75.0,
            lat_count=self.settings.ground_model_lat_count,
            equatorial_count=self.settings.ground_model_lt_count,
            min_sites_per_row=1,
            reference_time=target_times[0],
            visually_even=self.settings.uniform_ground_longitude_count,
        )
        site_mask = geographic_local_time_mask(
            lat,
            lon,
            lat_window=(self.settings.geo_lat_min, self.settings.geo_lat_max),
            local_time_window=(self.settings.local_time_min, self.settings.local_time_max),
            reference_time=target_times[0],
        )
        return lon[site_mask], lat[site_mask], station_labels, measured_values

    def _sampling(self, component, cadence):
        """Keep signed fields until all time windows can be matched."""
        if self.settings.ground_quantity == "variation":
            signed = None if component == "Magnitude" else component.removeprefix("Abs")
            return dict(component=signed, quantity="b")
        return dict(
            component=component,
            quantity=self.settings.ground_quantity,
            cadence_seconds=cadence,
            half_window_points=self.settings.dbdt_window_points,
        )

    def _curve_layers(
        self, fields, component, source_times, target_times, cadence, measured_values
    ):
        """Sample ground signals for map and station panels."""
        layers = []
        if measured_values is not None and np.any(np.isfinite(measured_values)):
            layers.append(
                dict(
                    series_key="measured",
                    label="Measured",
                    values=measured_values,
                    color="black",
                    linewidth=1.0,
                    alpha=0.82,
                    zorder=8,
                )
            )
        gap = "inductive_gap" in fields
        series = []
        if self.settings.show_dynamic:
            key, label = ("inductive_gap", "Inductive gap") if gap else ("dynamic", "Dynamic")
            series.append((key, label, "#D55E00", "-"))
        if self.settings.show_equilibrium and not gap:
            if "equilibrium" not in fields:
                raise ValueError(
                    "This simulation has no equilibrium output. Disable Equilibrium "
                    "ground curves, or rerun with save_equilibria=True."
                )
            series.append(("equilibrium", "Equilibrium", "#009E73", "-"))
        for key, label, color, style in series:
            field = fields[key]
            values = ground_signal_at_times(
                radial=field["radial"],
                tangential=field["tangential"],
                source_times=source_times,
                target_times=target_times,
                **self._sampling(component, cadence),
            )
            layers.append(
                dict(
                    series_key="dynamic" if key == "inductive_gap" else key,
                    label=label,
                    values=values,
                    color=color,
                    linestyle=style,
                    linewidth=1.0,
                    zorder=6 if key == "equilibrium" else 7,
                )
            )
        if layers and self.settings.ground_quantity == "variation":
            variations = field_variations([layer["values"] for layer in layers], component)
            for layer, values in zip(layers, variations, strict=True):
                layer["values"] = values
        return layers

    def _station_catalog(self):
        """Return the normalized station catalog and source path."""
        if self._station_catalog_cache is not None:
            return self._station_catalog_cache
        self._station_catalog_cache = load_station_catalog(
            self.settings.simulation_directory,
            station_data_directory=self.settings.station_data_directory,
        )
        return self._station_catalog_cache

    def _ground_curve_station_sites(self, target_times):
        """Return the filtered station catalog."""
        stations, _ = self._station_catalog()
        mask = geographic_local_time_mask(
            stations["GEOLAT"].to_numpy(dtype=float),
            stations["GEOLON"].to_numpy(dtype=float),
            lat_window=(self.settings.geo_lat_min, self.settings.geo_lat_max),
            local_time_window=(self.settings.local_time_min, self.settings.local_time_max),
            reference_time=target_times[0],
        )
        return stations.loc[mask].reset_index(drop=True)

    def _site_magnetic_latitude(self, lat, lon):
        """Return magnetic latitude used for low-latitude selection."""
        lat_arr = np.asarray(lat, dtype=float)
        lon_arr = np.asarray(lon, dtype=float)
        main_field = self.plot_data.geometry.main_field
        if main_field.kind in {"igrf", "kaiju_dipole"}:
            mlat = main_field.magnetic_latitude(
                self.plot_data.results.config.RI, 90.0 - lat_arr, lon_arr
            )
            return np.asarray(mlat, dtype=float)
        if main_field.kind == "dipole":
            mlat, _ = main_field.geo_to_model_coordinates(lat_arr, lon_arr)
            return np.asarray(mlat, dtype=float)
        raise ValueError(f"Unsupported main_field kind for magnetic latitude: {main_field.kind!r}")

    @staticmethod
    def _ground_value_scale(layers, *, fallback=10.0):
        """Choose a readable automatic curve value scale."""
        finite = []
        for layer in layers:
            values = np.asarray(layer["values"], dtype=float)
            valid = np.abs(values[np.isfinite(values)])
            if valid.size:
                finite.append(valid)
        if not finite:
            return 0.5 * float(fallback), float(fallback)
        display = float(np.nanpercentile(np.concatenate(finite), 95.0))
        if not np.isfinite(display) or display <= 0.0:
            display = float(fallback)
        display = float(np.ceil(2.0 * display))
        return 0.5 * display, display

    @staticmethod
    def _duration_label(time_index):
        """Return a compact duration label."""
        if len(time_index) < 2:
            return "0 s"
        total_seconds = int(round((time_index[-1] - time_index[0]).total_seconds()))
        minutes, seconds = divmod(max(total_seconds, 0), 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            parts = [f"{hours} h"]
            if minutes:
                parts.append(f"{minutes} m")
            if seconds and not minutes:
                parts.append(f"{seconds} s")
            return " ".join(parts)
        if minutes:
            return f"{minutes} m" if seconds == 0 else f"{minutes} m {seconds} s"
        return f"{seconds} s"

    @staticmethod
    def _scale_label(value, unit):
        """Return curve scale label."""
        value = float(value)
        if abs(value - round(value)) < 1e-9:
            return f"{int(round(value))} {unit}"
        if abs(value) < 1.0:
            return f"{value:.2g} {unit}"
        return f"{value:.1f} {unit}"

    def _reference_time(self, target_times):
        """Find the first occurrence of the chosen UTC time in view."""
        if not self.settings.show_reference_line:
            return None
        first = target_times[0]
        if first.tz is not None:
            first = first.tz_convert("UTC")
        marker = pd.Timestamp(
            f"{first.date()} {self.settings.reference_time_of_day_utc}", tz=first.tz
        )
        if marker < first:
            marker += pd.Timedelta(days=1)
        return marker if marker <= target_times[-1] else None

    def _ground_reference_line(self, target_times, display_scale):
        """Return the reference line payload for curve maps."""
        reference_time = self._reference_time(target_times)
        if reference_time is None:
            return None
        total_seconds = (target_times[-1] - target_times[0]).total_seconds()
        if total_seconds <= 0.0:
            return None
        position = (reference_time - target_times[0]).total_seconds() / total_seconds
        return {
            "position": position,
            "time": reference_time,
            "label": reference_time.strftime("%H:%M:%S UTC"),
            "color": "#0072B2",
            "linewidth": 1.5,
            "linestyle": (0, (1, 1)),
            "value_span": (2.0 / 3.0) * float(display_scale),
        }

    @staticmethod
    def _style_ground_map_axis(axis, data_projection, reference_time):
        axis.coastlines(color="0.5", linewidth=0.8, zorder=2)
        gridlines = axis.gridlines(
            crs=data_projection,
            draw_labels=True,
            linewidth=0.8,
            color="0.8",
            linestyle="--",
            zorder=1,
        )
        gridlines.top_labels = False
        gridlines.right_labels = False
        gridlines.xlabel_style = {"size": 10, "color": "0.25"}
        gridlines.ylabel_style = {"size": 10, "color": "0.25"}
        gridlines.xpadding = 8
        gridlines.ypadding = 8
        MapCoordinateContext.geographic(reference_time).apply_grid_labels(gridlines)

    def _draw_conductance_overlays(self, axis, data_projection, target_time):
        handles = []
        if not (
            self.settings.show_pedersen_conductance_overlay
            or self.settings.show_hall_conductance_overlay
        ):
            return handles

        model_time = (
            pd.Timestamp(target_time)
            - self._simulation_offset
            - pd.Timestamp(self.plot_data.results.config.t0)
        ) / pd.Timedelta(seconds=1)
        fields = self.plot_data.input_plot_data_at_time(model_time)

        overlay_specs = [
            (
                self.settings.show_pedersen_conductance_overlay,
                "SigmaP",
                "Pedersen conductance",
                "#6A3D9A",
                "-",
            ),
            (
                self.settings.show_hall_conductance_overlay,
                "SigmaH",
                "Hall conductance",
                "#1F78B4",
                (0, (4, 2)),
            ),
        ]
        base_levels = np.arange(5.0, 45.0, 5.0)
        for enabled, field_key, label, color, linestyle in overlay_specs:
            if not enabled or field_key not in fields:
                continue
            values = np.asarray(fields[field_key], dtype=float)
            finite = values[np.isfinite(values)]
            if finite.size == 0:
                continue
            levels = base_levels[
                (base_levels > np.nanmin(finite)) & (base_levels < np.nanmax(finite))
            ]
            if levels.size == 0:
                median = float(np.nanmedian(finite))
                if not np.isfinite(median) or median <= 0.0:
                    continue
                levels = np.array([median], dtype=float)
            axis.contour(
                self.plot_data.lon,
                self.plot_data.lat,
                values,
                levels=levels,
                colors=color,
                linewidths=0.65,
                linestyles=linestyle,
                alpha=0.72,
                transform=data_projection,
                zorder=2.35,
            )
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    linewidth=0.9,
                    linestyle=linestyle,
                    alpha=0.82,
                    label=label,
                )
            )
        return handles

    def _draw_low_latitude_curves(self, axis, data_projection, central_longitude):
        main_field = self.plot_data.geometry.main_field
        boundary = float(self.settings.min_abs_dip_latitude)
        dip_equator_style = {
            "color": "#0072B2",
            "linestyle": (0, (5, 3)),
            "linewidth": 1.0,
            "alpha": 0.9,
            "label": "_nolegend_",
        }
        low_latitude_style = {
            "color": "0.18",
            "linestyle": (0, (6, 3)),
            "linewidth": 1.0,
            "alpha": 0.9,
            "label": "_nolegend_",
        }
        traces = []
        if self.settings.show_dip_equator_curve:
            traces.append((0.0, dip_equator_style))
        if self.settings.show_low_latitude_curve and boundary > 0.0:
            for magnetic_latitude in (boundary, -boundary):
                traces.append((magnetic_latitude, low_latitude_style))
        for magnetic_latitude, style in traces:
            lat, lon = main_field.magnetic_latitude_trace_to_geographic(magnetic_latitude)
            finite = np.isfinite(lon) & np.isfinite(lat)
            if not np.any(finite):
                continue
            for lon_segment, lat_segment in split_wrapped_curve(
                lon[finite], lat[finite], central_longitude=central_longitude
            ):
                if lon_segment.size < 2:
                    continue
                axis.plot(lon_segment, lat_segment, transform=data_projection, zorder=2.6, **style)

        handles = []
        if self.settings.show_dip_equator_curve:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color="#0072B2",
                    linestyle=(0, (5, 3)),
                    linewidth=1.0,
                    alpha=0.9,
                    label=r"$\lambda_\mathrm{m} = 0^\circ$",
                )
            )
        if self.settings.show_low_latitude_curve and boundary > 0.0:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color="0.18",
                    linestyle=(0, (6, 3)),
                    linewidth=1.0,
                    alpha=0.9,
                    label=rf"$|\lambda_\mathrm{{m}}| = {boundary:g}^\circ$",
                )
            )
        return handles

    @staticmethod
    def _draw_zoom_window_lines(axis, data_projection, extent, central_longitude):
        extent_arr = np.asarray(extent, dtype=float).reshape(-1)
        if extent_arr.size < 4 or not np.all(np.isfinite(extent_arr[:4])):
            return
        lon_min, lon_max, lat_min, lat_max = [float(value) for value in extent_arr[:4]]
        if lon_max <= lon_min or lat_max <= lat_min:
            return
        horizontal_lon = np.linspace(lon_min, lon_max, 160)
        vertical_lat = np.linspace(lat_min, lat_max, 80)
        sides = [
            (horizontal_lon, np.full(horizontal_lon.shape, lat_min, dtype=float)),
            (np.full(vertical_lat.shape, lon_max, dtype=float), vertical_lat),
            (horizontal_lon[::-1], np.full(horizontal_lon.shape, lat_max, dtype=float)),
            (np.full(vertical_lat.shape, lon_min, dtype=float), vertical_lat[::-1]),
        ]
        style = {
            "color": "red",
            "linestyle": "--",
            "linewidth": 1.2,
            "alpha": 0.9,
            "transform": data_projection,
            "zorder": 2.8,
        }
        for lon_values, lat_values in sides:
            for lon_segment, lat_segment in split_wrapped_curve(
                lon_values, lat_values, central_longitude=central_longitude
            ):
                axis.plot(lon_segment, lat_segment, **style)

    @staticmethod
    def _curve_label_positions(
        lon,
        lat,
        layers,
        *,
        curve_width_deg,
        curve_height_deg,
        site_curve_scale,
        value_scale,
        scale_display_value,
        central_longitude,
        station_labels=None,
    ):
        if not layers:
            return np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
        reference_values = None
        for layer in layers:
            series_key = str(layer.get("series_key", "")).lower()
            if series_key == "measured":
                reference_values = np.asarray(layer["values"], dtype=float)
                break
        if reference_values is None:
            reference_values = np.asarray(layers[0]["values"], dtype=float)
        lon_arr = np.asarray(lon, dtype=float).reshape(-1)
        lat_arr = np.asarray(lat, dtype=float).reshape(-1)
        scale_arr = np.asarray(site_curve_scale, dtype=float).reshape(-1)
        value_scale = float(value_scale)
        vertical_axis_height = float(curve_height_deg) * (float(scale_display_value) / value_scale)
        label_offset = 0.2 * vertical_axis_height
        time_origin_offset = -0.5 * float(curve_width_deg)
        label_lon = wrap_longitudes(
            lon_arr + time_origin_offset, central_longitude=central_longitude
        )
        first_point_lat = lat_arr.copy()
        for site_index in range(lon_arr.size):
            values = reference_values[site_index]
            finite_indices = np.flatnonzero(np.isfinite(values))
            if finite_indices.size:
                first_value = values[finite_indices[0]]
                first_point_lat[site_index] = lat_arr[site_index] + float(
                    curve_height_deg
                ) * scale_arr[site_index] * (float(first_value) / value_scale)
        label_lat = first_point_lat + label_offset

        plot_lon = wrap_longitudes(label_lon, central_longitude=central_longitude)
        order = np.argsort(plot_lon, kind="mergesort")
        accepted = []
        lower_label_names = {"FCC", "NEW", "BSL", "ASP"}
        if station_labels is None:
            station_labels = [""] * lon_arr.size
        else:
            station_labels = list(station_labels)[: lon_arr.size]
            station_labels.extend([""] * (lon_arr.size - len(station_labels)))
        for site_index in order:
            lon_value = plot_lon[site_index]
            lat_value = label_lat[site_index]
            station_name = str(station_labels[site_index])
            collides = any(
                abs(lon_value - other_lon) < 5.0 and abs(lat_value - other_lat) < 1.25
                for other_lon, other_lat in accepted
            )
            if collides or lat_value > 88.0 or station_name.upper() in lower_label_names:
                label_lat[site_index] = first_point_lat[site_index] - label_offset
            accepted.append((lon_value, label_lat[site_index]))
        return label_lon, label_lat

    def _draw_curve_labels(
        self,
        axis,
        station_labels,
        lon,
        lat,
        layers,
        *,
        curve_width_deg,
        curve_height_deg,
        site_curve_scale,
        value_scale,
        scale_display_value,
        central_longitude,
        data_projection,
    ):
        label_lon, label_lat = self._curve_label_positions(
            lon,
            lat,
            layers,
            curve_width_deg=curve_width_deg,
            curve_height_deg=curve_height_deg,
            site_curve_scale=site_curve_scale,
            value_scale=value_scale,
            scale_display_value=scale_display_value,
            central_longitude=central_longitude,
            station_labels=station_labels,
        )
        label_zorders = curve_site_group_zorders(lon, central_longitude=central_longitude) + 0.04
        for station_code, station_lon, station_lat, zorder in zip(
            station_labels, label_lon, label_lat, label_zorders, strict=True
        ):
            axis.text(
                station_lon,
                station_lat,
                station_code,
                transform=data_projection,
                ha="center",
                va="center",
                fontsize=7.5,
                color="0.15",
                zorder=zorder,
            )


__all__ = ["GroundFigureRenderer"]
