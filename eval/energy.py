"""Honest energy & carbon accounting per request (Differentiator D3).

Uses `codecarbon` when installed and requested; otherwise falls back to a
documented TDP wall-time estimate clearly labeled with its method and limits.
"""

from __future__ import annotations

import time
from typing import Any

try:
    from codecarbon import EmissionsTracker  # type: ignore

    _HAS_CODECARBON = True
except ImportError:
    EmissionsTracker = None
    _HAS_CODECARBON = False


class EnergyTracker:
    """Context manager measuring energy (kWh, Wh/req) and CO2e per evaluation run."""

    def __init__(
        self,
        *,
        project_name: str = "p12-semantic-cache",
        n_requests: int = 1,
        tdp_watts: float = 65.0,
        carbon_intensity_g_per_kwh: float = 400.0,
        prefer_codecarbon: bool = True,
    ) -> None:
        self.project_name = project_name
        self.n_requests = max(1, int(n_requests))
        self.tdp_watts = float(tdp_watts)
        self.carbon_intensity_g_per_kwh = float(carbon_intensity_g_per_kwh)
        self.prefer_codecarbon = prefer_codecarbon
        self._t0: float = 0.0
        self._cc_tracker: Any | None = None
        self.report: dict[str, Any] = {}

    def __enter__(self) -> "EnergyTracker":
        self._t0 = time.perf_counter()
        if self.prefer_codecarbon and _HAS_CODECARBON:
            try:
                self._cc_tracker = EmissionsTracker(
                    project_name=self.project_name,
                    save_to_file=False,
                    log_level="error",
                )
                self._cc_tracker.start()
            except Exception:
                self._cc_tracker = None
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        elapsed_s = max(1e-9, time.perf_counter() - self._t0)
        if self._cc_tracker is not None:
            try:
                emissions_kg = float(self._cc_tracker.stop() or 0.0)
                energy_kwh = float(
                    getattr(self._cc_tracker, "_total_energy", None).kWh
                    if getattr(self._cc_tracker, "_total_energy", None) is not None
                    else (emissions_kg * 1000.0 / max(1e-6, self.carbon_intensity_g_per_kwh))
                )
                self.report = {
                    "method": "codecarbon",
                    "elapsed_s": elapsed_s,
                    "n_requests": self.n_requests,
                    "energy_kwh": energy_kwh,
                    "energy_wh_per_request": (energy_kwh * 1000.0) / self.n_requests,
                    "emissions_g_co2e": emissions_kg * 1000.0,
                    "limitations": (
                        "CodeCarbon estimates hardware power via RAPL/NVML/TDP models; "
                        "excludes remote Groq API data-center energy unless modeled separately."
                    ),
                }
                return
            except Exception:
                pass

        # Transparent TDP wall-time fallback.
        energy_kwh = (self.tdp_watts * elapsed_s) / 3_600_000.0
        emissions_g = energy_kwh * self.carbon_intensity_g_per_kwh
        self.report = {
            "method": "tdp_wall_time_estimate",
            "assumed_tdp_watts": self.tdp_watts,
            "assumed_grid_g_co2e_per_kwh": self.carbon_intensity_g_per_kwh,
            "elapsed_s": elapsed_s,
            "n_requests": self.n_requests,
            "energy_kwh": energy_kwh,
            "energy_wh_per_request": (energy_kwh * 1000.0) / self.n_requests,
            "emissions_g_co2e": emissions_g,
            "limitations": (
                "Fallback linear estimate (TDP_watts * elapsed_s / 3.6e6). Does not reflect "
                "dynamic CPU/GPU utilization, idle power draw, cooling PUE, or remote LLM "
                "inference energy. Install `codecarbon` for sensor-backed measurements."
            ),
        }
