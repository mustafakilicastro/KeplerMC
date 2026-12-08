#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KeplerMC - SB2 Radial Velocity MCMC Orbit Solver
================================================================================
An interactive PyQt5 desktop application for Keplerian orbital modeling and
Bayesian parameter estimation of double-lined spectroscopic binary (SB2)
systems using affine-invariant Markov Chain Monte Carlo (MCMC) sampling.

Acknowledgments:
    Developed with the guidance, foundational astrophysics instruction, and
    support of our professors and advisors.

Dependencies:
    - Python >= 3.10 (Tested on 3.13.5)
    - PyQt5 >= 5.15
    - NumPy >= 2.0
    - emcee >= 3.1
    - corner >= 2.2
    - Matplotlib >= 3.8
================================================================================
"""

from dataclasses import dataclass
import datetime
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import corner
import emcee
import matplotlib
import numpy as np

matplotlib.use("Qt5Agg")

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from PyQt5.QtCore import PYQT_VERSION_STR, QT_VERSION_STR, Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

# ==============================================================================
# APPLICATION CONSTANTS & FORMATTING MAPS
# ==============================================================================

APP_NAME = "KeplerMC"
APP_VERSION = "2.2.0"
SESSION_EXT = ".keplermc"

# IAU 2015 nominal solar radius in kilometers
R_SUN_KM = 695700.0

PARAM_DISPLAY_HTML: Dict[str, str] = {
    "T0": "T<sub>0</sub>",
    "P": "P",
    "ecc": "e",
    "omega": "ω",
    "K1": "K<sub>1</sub>",
    "K2": "K<sub>2</sub>",
    "Vgam": "V<sub>γ</sub>",
    "phaseShift": "φ<sub>shift</sub>",
}

PARAM_RESULT_LABELS: Dict[str, str] = {
    "T0": "T₀",
    "P": "P (d)",
    "ecc": "e",
    "omega": "ω (deg)",
    "K1": "K₁ (km/s)",
    "K2": "K₂ (km/s)",
    "Vgam": "V_γ (km/s)",
    "phaseShift": "φ_shift",
}


# ==============================================================================
# DATA MODEL FOR ORBITAL PARAMETERS
# ==============================================================================

@dataclass
class OrbitalParameter:
    """Strongly typed representation of a single Keplerian orbital parameter."""

    name: str
    value: float
    vary: bool
    min_val: float
    max_val: float
    pos_width: float
    latex_label: str
    low_err: float = np.nan
    high_err: float = np.nan

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "value": float(self.value),
            "vary": bool(self.vary),
            "min": "-inf"
            if np.isneginf(self.min_val)
            else ("inf" if np.isposinf(self.min_val) else float(self.min_val)),
            "max": "-inf"
            if np.isneginf(self.max_val)
            else ("inf" if np.isposinf(self.max_val) else float(self.max_val)),
            "pos_width": float(self.pos_width),
            "low_err": None if np.isnan(self.low_err) else float(self.low_err),
            "high_err": None if np.isnan(self.high_err) else float(self.high_err),
        }


def create_default_parameters() -> List[OrbitalParameter]:
    """Initialize default SB2 orbital parameters (T0 and P fixed; others free)."""
    return [
        OrbitalParameter("T0", 0.0, False, -np.inf, np.inf, 0.5, r"$T_0$"),
        OrbitalParameter("P", 0.0, False, 0.0, np.inf, 0.5, r"$P_{\rm orb}$"),
        OrbitalParameter("ecc", 0.0, True, 0.0, 0.999, 0.1, r"$e$"),
        OrbitalParameter("omega", 0.0, True, -360.0, 360.0, 10.0, r"$\omega$"),
        OrbitalParameter("K1", 0.0, True, 0.0, np.inf, 10.0, r"$K_1$"),
        OrbitalParameter("K2", 0.0, True, 0.0, np.inf, 10.0, r"$K_2$"),
        OrbitalParameter("Vgam", 0.0, True, -np.inf, np.inf, 5.0, r"$V_{\gamma}$"),
        OrbitalParameter("phaseShift", 0.0, True, -1.0, 1.0, 0.05, r"$\phi_{\rm shift}$"),
    ]


# ==============================================================================
# ASTROPHYSICAL & ORBITAL MODELING ENGINE
# ==============================================================================

def read_rv_file(filepath: str) -> Tuple[np.ndarray, bool]:
    """
    Read radial velocity measurements from an ASCII file.
    - If >= 3 columns exist: uses [Time, RV, Error] with inverse-variance weighting.
    - If 2 columns exist: uses [Time, RV] and assigns uniform unit error (1.0 km/s).
    Extra columns beyond the 3rd (e.g., orbital phase) are safely ignored.
    """
    data = np.loadtxt(filepath, comments="#", dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    if data.shape[1] < 2:
        raise ValueError("Input file must contain at least 2 columns (Time, RV).")

    if data.shape[1] >= 3:
        return data[:, [0, 1, 2]], True

    uniform_err = np.ones(len(data), dtype=np.float64)
    return np.column_stack((data[:, 0], data[:, 1], uniform_err)), False


def compute_orbital_phase(times: np.ndarray, period: float, t0: float) -> np.ndarray:
    """Compute orbital phases folded on period P and reference epoch T0."""
    if period == 0.0:
        return np.zeros_like(times, dtype=np.float64)
    return ((times - t0) / period) % 1.0


def solve_kepler_vectorized(
    mean_anom: np.ndarray, ecc: float, tol: float = 1e-10, max_iter: int = 100
) -> np.ndarray:
    """Solve Kepler's equation E - e*sin(E) = M via vectorized Newton-Raphson."""
    if ecc == 0.0:
        return mean_anom.copy()

    ecc_anom = mean_anom + ecc * np.sin(mean_anom)
    for _ in range(max_iter):
        f_val = ecc_anom - ecc * np.sin(ecc_anom) - mean_anom
        f_prime = 1.0 - ecc * np.cos(ecc_anom)
        delta = f_val / f_prime
        ecc_anom -= delta
        if np.max(np.abs(delta)) < tol:
            break
    return ecc_anom


def compute_sb2_rv(
    phases: np.ndarray,
    ecc: float,
    omega_deg: float,
    k1: float,
    k2: float,
    v_gamma: float,
    phase_shift: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate primary and secondary Keplerian radial velocities at given phases.
    Phase 0.0 corresponds to superior conjunction of the primary component.
    """
    ph_arr = np.atleast_1d(np.asarray(phases, dtype=np.float64))
    omega_rad = np.radians(omega_deg)
    ecosw = ecc * np.cos(omega_rad)

    true_anom_ref = (np.pi / 2.0) - omega_rad
    if abs(ecc) < 1.0:
        sqrt_factor = np.sqrt((1.0 + ecc) / (1.0 - ecc))
        ecc_anom_ref = 2.0 * np.arctan(np.tan(true_anom_ref / 2.0) / sqrt_factor)
    else:
        ecc_anom_ref = 0.0

    mean_anom_ref = ecc_anom_ref - ecc * np.sin(ecc_anom_ref)
    phase_zero = phase_shift - (mean_anom_ref / (2.0 * np.pi))

    mean_anom = 2.0 * np.pi * ((ph_arr - phase_zero) % 1.0)
    ecc_anom = solve_kepler_vectorized(mean_anom, ecc)

    if abs(ecc) < 1.0:
        true_anom = 2.0 * np.arctan2(
            np.sqrt(1.0 + ecc) * np.sin(ecc_anom / 2.0),
            np.sqrt(1.0 - ecc) * np.cos(ecc_anom / 2.0),
        )
    else:
        true_anom = np.zeros_like(ecc_anom)

    cos_term = np.cos(true_anom + omega_rad) + ecosw
    rv1_calc = k1 * cos_term + v_gamma
    rv2_calc = -k2 * cos_term + v_gamma
    return rv1_calc, rv2_calc


class KeplerianPosterior:
    """
    Fast, pre-indexed float64 log-posterior evaluator for emcee sampling.
    Avoids dictionary/string lookups inside the inner MCMC loop.
    """

    def __init__(
        self,
        parameters: List[OrbitalParameter],
        rv1_data: np.ndarray,
        rv2_data: np.ndarray,
    ):
        self.base_values = np.array([p.value for p in parameters], dtype=np.float64)
        self.free_indices = np.array(
            [i for i, p in enumerate(parameters) if p.vary], dtype=np.int64
        )
        self.min_bounds = np.array(
            [parameters[i].min_val for i in self.free_indices], dtype=np.float64
        )
        self.max_bounds = np.array(
            [parameters[i].max_val for i in self.free_indices], dtype=np.float64
        )

        self.t1 = rv1_data[:, 0]
        self.v1 = rv1_data[:, 1]
        self.inv_var1 = 1.0 / (rv1_data[:, 2] ** 2)
        self.log_norm1 = np.sum(np.log(2.0 * np.pi * (rv1_data[:, 2] ** 2)))

        self.t2 = rv2_data[:, 0]
        self.v2 = rv2_data[:, 1]
        self.inv_var2 = 1.0 / (rv2_data[:, 2] ** 2)
        self.log_norm2 = np.sum(np.log(2.0 * np.pi * (rv2_data[:, 2] ** 2)))

    def __call__(self, theta: np.ndarray) -> float:
        if np.any(theta < self.min_bounds) or np.any(theta > self.max_bounds):
            return -np.inf

        vals = self.base_values.copy()
        vals[self.free_indices] = theta

        t0, period, ecc, omega, k1, k2, v_gam, p_shift = vals

        rv1_model, _ = compute_sb2_rv(
            compute_orbital_phase(self.t1, period, t0), ecc, omega, k1, k2, v_gam, p_shift
        )
        _, rv2_model = compute_sb2_rv(
            compute_orbital_phase(self.t2, period, t0), ecc, omega, k1, k2, v_gam, p_shift
        )

        chi2_1 = np.sum(((self.v1 - rv1_model) ** 2) * self.inv_var1)
        chi2_2 = np.sum(((self.v2 - rv2_model) ** 2) * self.inv_var2)
        return float(-0.5 * (chi2_1 + self.log_norm1 + chi2_2 + self.log_norm2))


def initialize_walkers(
    parameters: List[OrbitalParameter], nwalkers: int
) -> Tuple[int, np.ndarray]:
    """Generate initial walker coordinates from triangular distributions."""
    free_params = [p for p in parameters if p.vary]
    ndim = len(free_params)
    if ndim == 0:
        raise ValueError("At least one parameter must be checked ('Free') to run MCMC.")

    limits = np.empty((ndim, 3), dtype=np.float64)
    for i, param in enumerate(free_params):
        if param.max_val < param.min_val:
            raise ValueError(f"Minimum bound for '{param.name}' cannot exceed maximum bound.")
        if param.value < param.min_val or param.value > param.max_val:
            raise ValueError(
                f"Initial value of '{param.name}' ({param.value}) lies outside "
                f"[{param.min_val}, {param.max_val}]."
            )

        low = param.value - param.pos_width / 2.0
        high = param.value + param.pos_width / 2.0

        if low >= param.min_val and high <= param.max_val:
            pass
        elif param.max_val - param.min_val < param.pos_width:
            low, high = param.min_val, param.max_val
        elif low < param.min_val and param.min_val + param.pos_width < param.max_val:
            low, high = param.min_val, param.min_val + param.pos_width
        elif high > param.max_val and param.max_val - param.pos_width > param.min_val:
            low, high = param.max_val - param.pos_width, param.max_val

        limits[i] = (low, param.value, high)

    pos = np.transpose(
        [np.random.triangular(lim[0], lim[1], lim[2], nwalkers) for lim in limits]
    ).astype(np.float64)
    return ndim, pos


def compute_msin3i(k1, k2, period, ecc, component: int):
    """Compute projected mass M * sin^3(i) in solar masses."""
    k_other = k1 if component == 2 else k2
    return 1.0361e-7 * k_other * ((k1 + k2) ** 2) * period * ((1.0 - ecc ** 2) ** 1.5)


def compute_asini_km(k1, k2, period, ecc, component: int):
    """Compute projected semi-major axis a * sin(i) in kilometers."""
    k_comp = k1 if component == 1 else k2
    return 1.3751e4 * k_comp * period * ((1.0 - ecc ** 2) ** 0.5)


# ==============================================================================
# DIALOG WINDOWS
# ==============================================================================

class ParamLimitsDialog(QDialog):
    """Modal dialog for editing parameter prior bounds (Min, Max) and walker width."""

    def __init__(self, parameters: List[OrbitalParameter], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Edit Parameter Bounds (Min, Max, Width)")
        self.resize(520, 380)
        self.parameters = [
            OrbitalParameter(
                p.name,
                p.value,
                p.vary,
                p.min_val,
                p.max_val,
                p.pos_width,
                p.latex_label,
                p.low_err,
                p.high_err,
            )
            for p in parameters
        ]
        self._init_ui()

    @staticmethod
    def _format_num(val: float) -> str:
        if np.isinf(val):
            return "inf" if val > 0 else "-inf"
        if np.isnan(val):
            return "NaN"
        return f"{val:.5f}"

    @staticmethod
    def _create_input_box(text_val: str) -> QLineEdit:
        line_edit = QLineEdit(str(text_val))
        line_edit.setAlignment(Qt.AlignCenter)
        line_edit.setStyleSheet(
            """
            QLineEdit {
                border: 1px solid #b0b0b0;
                border-radius: 3px;
                padding: 3px;
                background-color: #ffffff;
                font-size: 12px;
            }
            QLineEdit:focus {
                border: 1.5px solid #1565c0;
                background-color: #f0f7ff;
            }
            """
        )
        return line_edit

    def _init_ui(self):
        layout = QVBoxLayout(self)

        info_label = QLabel(
            "Configure lower/upper prior bounds (Min/Max) and initial walker spread (Width):"
        )
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["Parameter", "Min", "Max", "Width"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.verticalHeader().setVisible(False)
        self.table.setRowCount(len(self.parameters))

        for i, param in enumerate(self.parameters):
            disp_name = PARAM_DISPLAY_HTML.get(param.name, param.name)
            lbl_name = QLabel(disp_name)
            lbl_name.setAlignment(Qt.AlignCenter)
            lbl_name.setStyleSheet("font-size: 14px; font-weight: bold;")

            self.table.setCellWidget(i, 0, lbl_name)
            self.table.setCellWidget(i, 1, self._create_input_box(self._format_num(param.min_val)))
            self.table.setCellWidget(i, 2, self._create_input_box(self._format_num(param.max_val)))
            self.table.setCellWidget(i, 3, self._create_input_box(self._format_num(param.pos_width)))

        layout.addWidget(self.table)

        btn_layout = QHBoxLayout()
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)

        self.btn_save = QPushButton("Save & Apply")
        self.btn_save.setStyleSheet(
            "background-color: #2e7d32; color: white; font-weight: bold; padding: 6px 15px;"
        )
        self.btn_save.clicked.connect(self._save_and_accept)

        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_cancel)
        btn_layout.addWidget(self.btn_save)
        layout.addLayout(btn_layout)

    def _save_and_accept(self):
        try:
            for i, param in enumerate(self.parameters):
                min_str = self.table.cellWidget(i, 1).text().strip()
                max_str = self.table.cellWidget(i, 2).text().strip()
                width_str = self.table.cellWidget(i, 3).text().strip()

                param.min_val = (
                    -np.inf if min_str == "-inf" else (np.inf if min_str == "inf" else float(min_str))
                )
                param.max_val = (
                    -np.inf if max_str == "-inf" else (np.inf if max_str == "inf" else float(max_str))
                )
                param.pos_width = float(width_str)

            self.accept()
        except ValueError as exc:
            QMessageBox.critical(self, "Invalid Input", f"Please enter valid numeric bounds:\n{exc}")


class EphemerisDialog(QDialog):
    """Dialog for setting independent T0 and P values for JKTABSDIM export."""

    def __init__(
        self,
        t0_val: float = 0.0,
        t0_err: float = 0.0,
        p_val: float = 0.0,
        p_err: float = 0.0,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Ephemeris Parameters (T₀ & P)")
        self.resize(380, 220)
        self.t0_val = t0_val
        self.t0_err = t0_err
        self.p_val = p_val
        self.p_err = p_err
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        grid = QGridLayout()
        grid.setSpacing(10)

        grid.addWidget(QLabel("Reference Epoch (T₀):"), 0, 0)
        self.txt_t0 = QLineEdit(str(self.t0_val))
        grid.addWidget(self.txt_t0, 0, 1)

        grid.addWidget(QLabel("T₀ Uncertainty:"), 1, 0)
        self.txt_t0_err = QLineEdit(str(self.t0_err))
        grid.addWidget(self.txt_t0_err, 1, 1)

        grid.addWidget(QLabel("Orbital Period (P, days):"), 2, 0)
        self.txt_p = QLineEdit(str(self.p_val))
        grid.addWidget(self.txt_p, 2, 1)

        grid.addWidget(QLabel("P Uncertainty (days):"), 3, 0)
        self.txt_p_err = QLineEdit(str(self.p_err))
        grid.addWidget(self.txt_p_err, 3, 1)

        layout.addLayout(grid)

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)

        self.btn_save = QPushButton("Save")
        self.btn_save.setStyleSheet(
            "background-color: #2e7d32; color: white; font-weight: bold; padding: 6px 15px;"
        )
        self.btn_save.clicked.connect(self._save_values)

        btn_layout.addWidget(self.btn_cancel)
        btn_layout.addWidget(self.btn_save)
        layout.addLayout(btn_layout)

    def _save_values(self):
        try:
            self.t0_val = float(self.txt_t0.text().strip())
            self.t0_err = float(self.txt_t0_err.text().strip())
            self.p_val = float(self.txt_p.text().strip())
            self.p_err = float(self.txt_p_err.text().strip())
            self.accept()
        except ValueError:
            QMessageBox.critical(self, "Invalid Input", "Please enter valid numeric values.")


# ==============================================================================
# MCMC BACKGROUND WORKER THREAD
# ==============================================================================

class MCMCWorker(QThread):
    """Asynchronous worker thread executing emcee EnsembleSampler."""

    finished = pyqtSignal(object)
    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int)

    def __init__(
        self,
        nwalkers: int,
        num_steps: int,
        parameters: List[OrbitalParameter],
        rv1_data: np.ndarray,
        rv2_data: np.ndarray,
    ):
        super().__init__()
        self.nwalkers = nwalkers
        self.num_steps = num_steps
        self.parameters = parameters
        self.rv1_data = rv1_data
        self.rv2_data = rv2_data

    def run(self):
        try:
            self.log_signal.emit(
                f"Initializing MCMC sampler ({self.nwalkers} walkers, {self.num_steps} steps)..."
            )
            ndim, pos = initialize_walkers(self.parameters, self.nwalkers)

            if self.nwalkers < 2 * ndim:
                raise ValueError(
                    f"Number of walkers ({self.nwalkers}) must be at least 2 × ndim ({2 * ndim})."
                )

            posterior_fn = KeplerianPosterior(self.parameters, self.rv1_data, self.rv2_data)
            sampler = emcee.EnsembleSampler(self.nwalkers, ndim, posterior_fn)

            update_interval = max(1, self.num_steps // 100)
            for step, _ in enumerate(sampler.sample(pos, iterations=self.num_steps), 1):
                if step % update_interval == 0 or step == self.num_steps:
                    pct = int((step / self.num_steps) * 100)
                    self.progress_signal.emit(pct)

            self.log_signal.emit("MCMC sampling completed successfully.")
            self.finished.emit(sampler)
        except Exception as exc:
            self.log_signal.emit(f"MCMC Error: {exc}")
            self.finished.emit(None)


# ==============================================================================
# MAIN APPLICATION WINDOW
# ==============================================================================

class KeplerMCMainWindow(QMainWindow):
    """Main graphical interface for KeplerMC."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} - SB2 Radial Velocity MCMC Orbit Solver")
        self.resize(1420, 920)

        self.parameters: List[OrbitalParameter] = create_default_parameters()
        self.sampler: Optional[emcee.EnsembleSampler] = None
        self.saved_chain_samples: Optional[np.ndarray] = None

        # Separate RV1 & RV2 observational datasets
        self.rv1_matrix: Optional[list] = None
        self.rv1_path: str = ""
        self.rv1_has_err: bool = True

        self.rv2_matrix: Optional[list] = None
        self.rv2_path: str = ""
        self.rv2_has_err: bool = True

        # Optional independent ephemeris values for JKTABSDIM export
        self.custom_t0: float = 0.0
        self.custom_t0_err: float = 0.0
        self.custom_p: float = 0.0
        self.custom_p_err: float = 0.0

        self.param_widgets: Dict[str, Tuple[QLineEdit, QCheckBox]] = {}
        self.worker: Optional[MCMCWorker] = None

        self._init_ui()
        self._apply_stylesheet()

    def _get_param(self, name: str) -> OrbitalParameter:
        for param in self.parameters:
            if param.name == name:
                return param
        raise KeyError(f"Unknown parameter: {name}")

    def _init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        # ----------------------------------------------------------------------
        # LEFT CONTROL PANEL
        # ----------------------------------------------------------------------
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        # 1. Project & Session Management
        proj_group = QGroupBox("Project & Session")
        proj_grid = QGridLayout(proj_group)

        proj_grid.addWidget(QLabel("System Name:"), 0, 0)
        self.txt_system_name = QLineEdit()
        self.txt_system_name.setPlaceholderText("e.g., HD 172167")
        proj_grid.addWidget(self.txt_system_name, 0, 1)

        self.btn_save_session = QPushButton(f"Save Session ({SESSION_EXT})")
        self.btn_save_session.setStyleSheet(
            "background-color: #2e7d32; color: white; font-weight: bold;"
        )
        self.btn_save_session.clicked.connect(self.save_session)

        self.btn_load_session = QPushButton(f"Load Session ({SESSION_EXT})")
        self.btn_load_session.setStyleSheet(
            "background-color: #1565c0; color: white; font-weight: bold;"
        )
        self.btn_load_session.clicked.connect(self.load_session)

        proj_grid.addWidget(self.btn_save_session, 1, 0)
        proj_grid.addWidget(self.btn_load_session, 1, 1)
        left_layout.addWidget(proj_group)

        # 2. Observational Data (Separate RV1 & RV2 Files)
        data_group = QGroupBox("1. Observational Data")
        data_vbox = QVBoxLayout(data_group)

        data_hint = QLabel(
            "Load primary (RV1) and secondary (RV2) files [Time, RV] or [Time, RV, Error]:"
        )
        data_hint.setStyleSheet("color: #333; font-size: 12px;")
        data_hint.setWordWrap(True)
        data_vbox.addWidget(data_hint)

        rv_files_layout = QHBoxLayout()

        # Primary RV1 column
        vbox_rv1 = QVBoxLayout()
        self.btn_load_rv1 = QPushButton("Load RV1 (.dat / .txt)")
        self.btn_load_rv1.clicked.connect(self.load_rv1_data)
        self.lbl_rv1_status = QLabel("No RV1 file selected")
        self.lbl_rv1_status.setStyleSheet("color: #555; font-size: 11px;")
        self.lbl_rv1_status.setWordWrap(True)
        vbox_rv1.addWidget(self.btn_load_rv1)
        vbox_rv1.addWidget(self.lbl_rv1_status)

        # Secondary RV2 column
        vbox_rv2 = QVBoxLayout()
        self.btn_load_rv2 = QPushButton("Load RV2 (.dat / .txt)")
        self.btn_load_rv2.clicked.connect(self.load_rv2_data)
        self.lbl_rv2_status = QLabel("No RV2 file selected")
        self.lbl_rv2_status.setStyleSheet("color: #555; font-size: 11px;")
        self.lbl_rv2_status.setWordWrap(True)
        vbox_rv2.addWidget(self.btn_load_rv2)
        vbox_rv2.addWidget(self.lbl_rv2_status)

        rv_files_layout.addLayout(vbox_rv1)
        rv_files_layout.addLayout(vbox_rv2)
        data_vbox.addLayout(rv_files_layout)
        left_layout.addWidget(data_group)

        # 3. Orbital Model Parameters
        param_group = QGroupBox("2. Orbital Model Parameters")
        param_grid = QGridLayout(param_group)
        param_grid.setVerticalSpacing(7)
        param_grid.setHorizontalSpacing(15)

        headers = [("Parameter", 0), ("Value", 1), ("Free", 2)]
        for text, col in headers:
            lbl = QLabel(text)
            lbl.setStyleSheet("font-weight: bold; color: #222; font-size: 14px;")
            lbl.setAlignment(Qt.AlignCenter)
            param_grid.addWidget(lbl, 0, col)

        header_line = QFrame()
        header_line.setFrameShape(QFrame.HLine)
        header_line.setFrameShadow(QFrame.Sunken)
        header_line.setStyleSheet("QFrame { border: none; background-color: #b0b0b0; max-height: 1px; }")
        param_grid.addWidget(header_line, 1, 0, 1, 3)

        param_grid.setColumnStretch(0, 1)
        param_grid.setColumnStretch(1, 3)
        param_grid.setColumnStretch(2, 1)

        for i, param in enumerate(self.parameters):
            disp_name = PARAM_DISPLAY_HTML.get(param.name, param.name)

            lbl_name = QLabel(disp_name)
            lbl_name.setStyleSheet("font-size: 15px; font-weight: bold; color: #111;")
            lbl_name.setAlignment(Qt.AlignCenter)

            txt_val = QLineEdit(self._format_num(param.value))
            txt_val.setAlignment(Qt.AlignCenter)
            txt_val.setStyleSheet(
                """
                QLineEdit {
                    border: 1px solid #b0b0b0;
                    border-radius: 3px;
                    padding: 4px;
                    background-color: #ffffff;
                    font-size: 13px;
                }
                QLineEdit:focus {
                    border: 1.5px solid #1565c0;
                    background-color: #f0f7ff;
                }
                """
            )

            chk_vary = QCheckBox()
            chk_vary.setChecked(param.vary)
            chk_vary.setToolTip("Check to fit this parameter during MCMC sampling")

            row_idx = i + 2
            param_grid.addWidget(lbl_name, row_idx, 0)
            param_grid.addWidget(txt_val, row_idx, 1)
            param_grid.addWidget(chk_vary, row_idx, 2, Qt.AlignCenter)

            self.param_widgets[param.name] = (txt_val, chk_vary)

        left_layout.addWidget(param_group)

        self.btn_edit_limits = QPushButton("Edit Parameter Bounds (Min, Max, Width)")
        self.btn_edit_limits.setStyleSheet(
            "background-color: #d97706; color: white; font-weight: bold; padding: 7px;"
        )
        self.btn_edit_limits.clicked.connect(self.open_limits_dialog)
        left_layout.addWidget(self.btn_edit_limits)

        # 4. MCMC Sampler Settings
        mcmc_group = QGroupBox("3. MCMC Sampler Settings")
        mcmc_vbox = QVBoxLayout(mcmc_group)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Walkers:"))
        self.spin_walkers = QSpinBox()
        self.spin_walkers.setRange(4, 500)
        self.spin_walkers.setValue(25)
        row1.addWidget(self.spin_walkers)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Steps:"))
        self.spin_steps = QSpinBox()
        self.spin_steps.setRange(100, 100000)
        self.spin_steps.setSingleStep(100)
        self.spin_steps.setValue(10000)
        self.spin_steps.valueChanged.connect(self._on_steps_changed)
        row2.addWidget(self.spin_steps)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("Burn-in (Discard):"))
        self.spin_discard = QSpinBox()
        self.spin_discard.setRange(0, 50000)
        self.spin_discard.setValue(2000)
        row3.addWidget(self.spin_discard)

        mcmc_vbox.addLayout(row1)
        mcmc_vbox.addLayout(row2)
        mcmc_vbox.addLayout(row3)
        left_layout.addWidget(mcmc_group)

        # 5. Execution Controls
        btn_layout = QHBoxLayout()
        self.btn_plot_init = QPushButton("Plot Model Curve")
        self.btn_plot_init.clicked.connect(self.plot_initial_fit)

        self.btn_run_mcmc = QPushButton("Run MCMC")
        self.btn_run_mcmc.setStyleSheet(
            "background-color: #2b5b84; color: white; font-weight: bold; font-size: 13px;"
        )
        self.btn_run_mcmc.clicked.connect(self.start_mcmc)

        btn_layout.addWidget(self.btn_plot_init)
        btn_layout.addWidget(self.btn_run_mcmc)
        left_layout.addLayout(btn_layout)

        # 6. Activity Log Box
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(90)
        self.log_box.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        left_layout.addWidget(self.log_box, 1)

        # 7. JKTABSDIM Export (Uniform Button Styling & Equal Widths)
        jkt_group = QGroupBox("JKTABSDIM Export")
        jkt_layout = QHBoxLayout(jkt_group)

        btn_jkt_common = "color: white; font-weight: bold; padding: 8px; font-size: 12px;"

        self.btn_open_t0_p = QPushButton("Set T₀ & P")
        self.btn_open_t0_p.setStyleSheet(f"background-color: #1565c0; {btn_jkt_common}")
        self.btn_open_t0_p.clicked.connect(self.open_ephemeris_dialog)

        self.btn_save_jkt = QPushButton("Export JKTABSDIM")
        self.btn_save_jkt.setStyleSheet(f"background-color: #2e7d32; {btn_jkt_common}")
        self.btn_save_jkt.clicked.connect(self.save_jktabsdim_format)

        jkt_layout.addWidget(self.btn_open_t0_p, 1)
        jkt_layout.addWidget(self.btn_save_jkt, 1)
        left_layout.addWidget(jkt_group)

        # ----------------------------------------------------------------------
        # RIGHT OUTPUT TABS
        # ----------------------------------------------------------------------
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        self.tabs = QTabWidget()

        # Tab 1: Radial Velocity Curve
        self.tab_rv = QWidget()
        self.layout_rv = QVBoxLayout(self.tab_rv)
        self.fig_rv = Figure(figsize=(8, 6))
        self.fig_rv.set_tight_layout(True)
        self.canvas_rv = FigureCanvas(self.fig_rv)
        self.toolbar_rv = NavigationToolbar(self.canvas_rv, self.tab_rv)

        rv_top_bar = QHBoxLayout()
        rv_top_bar.addWidget(self.toolbar_rv)
        rv_top_bar.addStretch()

        self.chk_show_legend = QCheckBox("Show Legend")
        self.chk_show_legend.setChecked(False)
        self.chk_show_legend.setStyleSheet("font-weight: bold; font-size: 12px; color: #000000;")
        self.chk_show_legend.stateChanged.connect(self.plot_initial_fit)
        rv_top_bar.addWidget(self.chk_show_legend)

        self.layout_rv.addLayout(rv_top_bar)
        self.layout_rv.addWidget(self.canvas_rv)
        self.tabs.addTab(self.tab_rv, "Radial Velocity Curve")

        # Tab 2: Corner Plot
        self.tab_corner = QWidget()
        self.layout_corner = QVBoxLayout(self.tab_corner)
        self.fig_corner = Figure(figsize=(8, 6))
        self.canvas_corner = FigureCanvas(self.fig_corner)
        self.toolbar_corner = NavigationToolbar(self.canvas_corner, self.tab_corner)
        self.layout_corner.addWidget(self.toolbar_corner)
        self.layout_corner.addWidget(self.canvas_corner)
        self.tabs.addTab(self.tab_corner, "Corner Plot")

        # Tab 3: Parameter Chains
        self.tab_trace = QWidget()
        self.layout_trace = QVBoxLayout(self.tab_trace)
        self.fig_trace = Figure(figsize=(8, 6))
        self.fig_trace.set_tight_layout(True)
        self.canvas_trace = FigureCanvas(self.fig_trace)
        self.toolbar_trace = NavigationToolbar(self.canvas_trace, self.tab_trace)
        self.layout_trace.addWidget(self.toolbar_trace)
        self.layout_trace.addWidget(self.canvas_trace)
        self.tabs.addTab(self.tab_trace, "Parameter Chains")

        # Tab 4: Results
        self.tab_results = QWidget()
        self.layout_results = QVBoxLayout(self.tab_results)
        self.txt_results = QTextEdit()
        self.txt_results.setReadOnly(True)
        self.txt_results.setStyleSheet(
            "font-family: 'DejaVu Sans Mono', Consolas, Monospace; font-size: 15px; line-height: 1.4;"
        )
        self.layout_results.addWidget(self.txt_results)
        self.tabs.addTab(self.tab_results, "Results")

        # Tab 5: System Info
        self.tab_info = QWidget()
        self.layout_info = QVBoxLayout(self.tab_info)
        self.txt_info = QTextEdit()
        self.txt_info.setReadOnly(True)
        self.txt_info.setStyleSheet(
            "font-family: Consolas, Monospace; font-size: 13px; background-color: #fafafa;"
        )
        self._populate_library_info()
        self.layout_info.addWidget(self.txt_info)
        self.tabs.addTab(self.tab_info, "System Info")

        right_layout.addWidget(self.tabs)

        # Progress Bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setStyleSheet(
            """
            QProgressBar {
                border: 1px solid #bcbcbc;
                border-radius: 4px;
                text-align: center;
                font-weight: bold;
                height: 22px;
            }
            QProgressBar::chunk {
                background-color: #2e7d32;
                width: 10px;
            }
            """
        )
        right_layout.addWidget(self.progress_bar)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left_panel)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_scroll.setFrameShape(QFrame.NoFrame)

        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setSizes([450, 970])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

    def _apply_stylesheet(self):
        self.setStyleSheet(
            """
            QMainWindow { background-color: #f5f5f5; }
            QGroupBox {
                font-size: 14px;
                font-weight: bold;
                border: 1px solid #cccccc;
                border-radius: 5px;
                margin-top: 12px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                font-size: 14px;
                color: #1565c0;
                font-weight: bold;
            }
            QPushButton {
                padding: 6px;
                border-radius: 3px;
                background-color: #e0e0e0;
            }
            QPushButton:hover { background-color: #d0d0d0; }
            """
        )

    def _populate_library_info(self):
        info_lines = [
            "==========================================================",
            f" {APP_NAME} v{APP_VERSION} - SYSTEM & ENVIRONMENT INFORMATION",
            "==========================================================\n",
            f" Python Version      : {sys.version.split()[0]}",
            f" Operating System    : {sys.platform}",
            f" PyQt Framework      : {PYQT_VERSION_STR} (Qt: {QT_VERSION_STR})",
            f" NumPy               : {np.__version__} (float64 precision)",
            f" emcee (MCMC)        : {emcee.__version__}",
            f" corner              : {corner.__version__}",
            f" Matplotlib          : {matplotlib.__version__}",
            "\n----------------------------------------------------------",
            " Scientific Scope:",
            " - Double-lined Spectroscopic Binary (SB2) Orbital Fitting",
            " - Weighted (3-col) & Unweighted (2-col) RV Support",
            " - Affine-Invariant Ensemble MCMC Parameter Estimation",
            " - Direct Export to JKTABSDIM Physical Dimensions Format",
            "==========================================================",
        ]
        self.txt_info.setText("\n".join(info_lines))

    def log(self, message: str):
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.log_box.append(f"[{timestamp}] {message}")
        self.log_box.verticalScrollBar().setValue(self.log_box.verticalScrollBar().maximum())

    def _on_steps_changed(self, new_step_count: int):
        self.spin_discard.setValue(int(new_step_count * 0.20))

    @staticmethod
    def _format_num(val: float) -> str:
        if np.isinf(val):
            return "inf" if val > 0 else "-inf"
        if np.isnan(val):
            return "NaN"
        return f"{val:.5f}"

    def populate_param_table(self):
        for param in self.parameters:
            if param.name in self.param_widgets:
                txt_val, chk_vary = self.param_widgets[param.name]
                txt_val.setText(self._format_num(param.value))
                chk_vary.setChecked(param.vary)

    def read_param_table(self):
        for param in self.parameters:
            if param.name in self.param_widgets:
                txt_val, chk_vary = self.param_widgets[param.name]
                try:
                    param.value = float(txt_val.text().strip())
                except ValueError:
                    pass
                param.vary = chk_vary.isChecked()

    def open_limits_dialog(self):
        dialog = ParamLimitsDialog(self.parameters, parent=self)
        if dialog.exec_() == QDialog.Accepted:
            self.parameters = dialog.parameters
            self.log("Parameter bounds (Min, Max, Width) updated.")

    def open_ephemeris_dialog(self):
        init_t0 = self.custom_t0 if self.custom_t0 != 0.0 else self._get_param("T0").value
        init_p = self.custom_p if self.custom_p != 0.0 else self._get_param("P").value

        dlg = EphemerisDialog(init_t0, self.custom_t0_err, init_p, self.custom_p_err, parent=self)
        if dlg.exec_() == QDialog.Accepted:
            self.custom_t0 = dlg.t0_val
            self.custom_t0_err = dlg.t0_err
            self.custom_p = dlg.p_val
            self.custom_p_err = dlg.p_err
            self.log(
                f"Stored JKTABSDIM ephemeris: T₀ = {self.custom_t0} ± {self.custom_t0_err}, "
                f"P = {self.custom_p} ± {self.custom_p_err} d."
            )

    def save_jktabsdim_format(self):
        """Export fitted orbital parameters to a JKTABSDIM-compatible .in file."""
        sys_name = self.txt_system_name.text().strip() or "jktabsdim_input"
        default_fn = f"{sys_name}.in"

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export JKTABSDIM Input File",
            default_fn,
            "JKTABSDIM Input Files (*.in *.dat *.txt)",
        )
        if not file_path:
            return

        def get_sym_err(p_name: str) -> float:
            p = self._get_param(p_name)
            if np.isnan(p.low_err) or np.isnan(p.high_err):
                return 0.0
            return float((abs(p.low_err) + abs(p.high_err)) / 2.0)

        p_param = self._get_param("P")
        k1_param = self._get_param("K1")
        k2_param = self._get_param("K2")
        ecc_param = self._get_param("ecc")

        p_val = self.custom_p if self.custom_p != 0.0 else p_param.value
        p_err = self.custom_p_err if self.custom_p != 0.0 else get_sym_err("P")

        k1_val, k1_err = k1_param.value, get_sym_err("K1")
        k2_val, k2_err = k2_param.value, get_sym_err("K2")
        ecc_val, ecc_err = ecc_param.value, get_sym_err("ecc")

        lines = [
            f"{p_val:.8f} {k1_val:.2f} {k2_val:.2f} {ecc_val:.8f} 90.0000000000 -100.0 -100.0",
            f"{p_err:.8f} {k1_err:.2f} {k2_err:.2f} {ecc_err:.8f} 0.0000000000 -100.0 -100.0",
            "-100 -100 -100.0 -100",
            "-100 -100 -100",
            "-100.0 -100.0 -100.0 -100.0 -100.0 -100.0 -100.0 -100.0 -100.0",
            "-100.0 -100.0 -100.0 -100.0 -100.0 -100.0 -100.0 -100.0 -100.0",
            "-100.0 -100.0 -100.0 -100.0 -100.0 -100.0 -100.0 -100.0 -100.0",
            "-100.0 -100.0 -100.0 -100.0 -100.0 -100.0 -100.0 -100.0 -100.0",
        ]

        try:
            with open(file_path, "w", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
            self.log(f"Exported JKTABSDIM file: {file_path}")
            QMessageBox.information(
                self, "Export Successful", f"JKTABSDIM input file saved to:\n{file_path}"
            )
        except OSError as exc:
            QMessageBox.critical(self, "File Error", f"Could not write file:\n{exc}")

    # --------------------------------------------------------------------------
    # DATA LOADING (RV1 & RV2)
    # --------------------------------------------------------------------------

    def _load_component_file(self, component_label: str) -> Optional[Tuple[np.ndarray, str, bool]]:
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"Select {component_label} Data File",
            "",
            "Data Files (*.dat *.txt *.csv);;All Files (*)",
        )
        if not path:
            return None

        try:
            data, has_err = read_rv_file(path)
            return data, path, has_err
        except Exception as exc:
            QMessageBox.critical(self, "Data Error", f"Failed to load {component_label}:\n{exc}")
            return None

    def load_rv1_data(self):
        result = self._load_component_file("RV1")
        if result is not None:
            data, path, has_err = result
            self.rv1_matrix = data.tolist()
            self.rv1_path = path
            self.rv1_has_err = has_err
            err_tag = "with errors" if has_err else "no errors"
            self.lbl_rv1_status.setText(f"{os.path.basename(path)} ({len(data)} pts, {err_tag})")
            self.log(
                f"Loaded RV1: {os.path.basename(path)} ({len(data)} pts, "
                f"{'error column detected' if has_err else '2 columns only -> uniform weight'})."
            )

    def load_rv2_data(self):
        result = self._load_component_file("RV2")
        if result is not None:
            data, path, has_err = result
            self.rv2_matrix = data.tolist()
            self.rv2_path = path
            self.rv2_has_err = has_err
            err_tag = "with errors" if has_err else "no errors"
            self.lbl_rv2_status.setText(f"{os.path.basename(path)} ({len(data)} pts, {err_tag})")
            self.log(
                f"Loaded RV2: {os.path.basename(path)} ({len(data)} pts, "
                f"{'error column detected' if has_err else '2 columns only -> uniform weight'})."
            )

    def get_rv_arrays(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self.rv1_matrix is None or self.rv2_matrix is None:
            return None, None
        return (
            np.array(self.rv1_matrix, dtype=np.float64),
            np.array(self.rv2_matrix, dtype=np.float64),
        )

    # --------------------------------------------------------------------------
    # PLOTTING & MCMC EXECUTION
    # --------------------------------------------------------------------------

    def plot_initial_fit(self):
        rv1_arr, rv2_arr = self.get_rv_arrays()
        if rv1_arr is None or rv2_arr is None:
            QMessageBox.warning(
                self, "Missing Data", "Please load both RV1 and RV2 observational files first."
            )
            return

        self.read_param_table()
        self.fig_rv.clear()

        t0 = self._get_param("T0").value
        period = self._get_param("P").value
        ecc = self._get_param("ecc").value
        omega = self._get_param("omega").value
        k1 = self._get_param("K1").value
        k2 = self._get_param("K2").value
        v_gam = self._get_param("Vgam").value
        p_shift = self._get_param("phaseShift").value

        gs = self.fig_rv.add_gridspec(4, 1)
        ax_rv = self.fig_rv.add_subplot(gs[0:3, :])
        ax_res = self.fig_rv.add_subplot(gs[3, :], sharex=ax_rv)

        ph1 = compute_orbital_phase(rv1_arr[:, 0], period, t0)
        ph2 = compute_orbital_phase(rv2_arr[:, 0], period, t0)

        if self.rv1_has_err:
            ax_rv.errorbar(ph1, rv1_arr[:, 1], yerr=rv1_arr[:, 2], fmt="bo", ms=4, label="Primary (RV1)")
        else:
            ax_rv.plot(ph1, rv1_arr[:, 1], "bo", ms=4, label="Primary (RV1)")

        if self.rv2_has_err:
            ax_rv.errorbar(ph2, rv2_arr[:, 1], yerr=rv2_arr[:, 2], fmt="ro", ms=4, label="Secondary (RV2)")
        else:
            ax_rv.plot(ph2, rv2_arr[:, 1], "ro", ms=4, label="Secondary (RV2)")

        ph_grid = np.linspace(-0.1, 1.1, 400, dtype=np.float64)
        model_rv1, model_rv2 = compute_sb2_rv(ph_grid, ecc, omega, k1, k2, v_gam, p_shift)

        ax_rv.plot(ph_grid, model_rv1, "b:")
        ax_rv.plot(ph_grid, model_rv2, "r:")
        ax_rv.axhline(v_gam, color="black", linestyle="--", linewidth=1.2, label=r"$V_{\gamma}$")
        ax_rv.set_ylabel("Radial Velocity (km/s)")

        if self.chk_show_legend.isChecked():
            ax_rv.legend()

        obs_model_rv1, _ = compute_sb2_rv(ph1, ecc, omega, k1, k2, v_gam, p_shift)
        _, obs_model_rv2 = compute_sb2_rv(ph2, ecc, omega, k1, k2, v_gam, p_shift)

        if self.rv1_has_err:
            ax_res.errorbar(ph1, rv1_arr[:, 1] - obs_model_rv1, yerr=rv1_arr[:, 2], fmt="bo", ms=4)
        else:
            ax_res.plot(ph1, rv1_arr[:, 1] - obs_model_rv1, "bo", ms=4)

        if self.rv2_has_err:
            ax_res.errorbar(ph2, rv2_arr[:, 1] - obs_model_rv2, yerr=rv2_arr[:, 2], fmt="ro", ms=4)
        else:
            ax_res.plot(ph2, rv2_arr[:, 1] - obs_model_rv2, "ro", ms=4)

        ax_res.axhline(0.0, color="k", linestyle=":")
        ax_res.set_xlabel("Orbital Phase")
        ax_res.set_ylabel("O - C (km/s)")

        self.fig_rv.tight_layout(pad=1.5)
        self.canvas_rv.draw()

    def start_mcmc(self):
        rv1_arr, rv2_arr = self.get_rv_arrays()
        if rv1_arr is None or rv2_arr is None:
            QMessageBox.warning(
                self, "Missing Data", "Please load both RV1 and RV2 observational files first."
            )
            return

        self.read_param_table()
        free_params = [p for p in self.parameters if p.vary]
        ndim = len(free_params)
        nwalkers = self.spin_walkers.value()
        num_steps = self.spin_steps.value()

        if ndim == 0:
            QMessageBox.warning(
                self,
                "Configuration Error",
                "Check 'Free' for at least one parameter before running MCMC.",
            )
            return

        if nwalkers < 2 * ndim:
            QMessageBox.warning(
                self,
                "Walker Count Warning",
                f"emcee requires at least 2 × ndim ({2 * ndim}) walkers for {ndim} free parameters.",
            )
            return

        self.btn_run_mcmc.setEnabled(False)
        self.progress_bar.setValue(0)

        params_copy = [
            OrbitalParameter(
                p.name,
                p.value,
                p.vary,
                p.min_val,
                p.max_val,
                p.pos_width,
                p.latex_label,
                p.low_err,
                p.high_err,
            )
            for p in self.parameters
        ]

        self.worker = MCMCWorker(nwalkers, num_steps, params_copy, rv1_arr, rv2_arr)
        self.worker.log_signal.connect(self.log)
        self.worker.progress_signal.connect(self.progress_bar.setValue)
        self.worker.finished.connect(self._on_mcmc_finished)
        self.worker.start()

    def _on_mcmc_finished(self, sampler: Optional[emcee.EnsembleSampler]):
        self.btn_run_mcmc.setEnabled(True)
        if sampler is None:
            return

        self.progress_bar.setValue(100)
        self.sampler = sampler
        self.saved_chain_samples = sampler.get_chain()
        self.update_results_and_plots(self.spin_discard.value())

    def update_results_and_plots(self, discard: int):
        if self.saved_chain_samples is None:
            return

        chain = np.asarray(self.saved_chain_samples, dtype=np.float64)
        if discard >= chain.shape[0]:
            discard = 0

        chain_discarded = chain[discard:, :, :]
        flat_samples = chain_discarded.reshape(-1, chain.shape[2])
        free_params = [p for p in self.parameters if p.vary]

        for i, param in enumerate(free_params):
            quantiles = np.percentile(flat_samples[:, i], [0.3, 50.0, 99.7])
            diffs = np.diff(quantiles)
            param.value = float(quantiles[1])
            param.low_err = float(diffs[0])
            param.high_err = float(diffs[1])

        # Clear uncertainties for fixed parameters
        for param in self.parameters:
            if not param.vary:
                param.low_err = np.nan
                param.high_err = np.nan

        self.populate_param_table()

        # 1. Parameter Chains (Trace Plot)
        self.fig_trace.clear()
        ndim = chain.shape[2]
        labels = [p.latex_label for p in free_params]
        axes = self.fig_trace.subplots(ndim, 1, sharex=True)
        if ndim == 1:
            axes = [axes]

        for i in range(ndim):
            axes[i].plot(chain[:, :, i], "k", alpha=0.3)
            axes[i].set_ylabel(labels[i])
        axes[-1].set_xlabel("Step Number")
        self.fig_trace.tight_layout(pad=1.5)
        self.canvas_trace.draw()

        # 2. Corner Plot
        self.fig_corner.clear()
        truths = [p.value for p in free_params]
        corner.corner(
            flat_samples,
            labels=labels,
            truths=truths,
            show_titles=True,
            title_fmt=".3f",
            title_kwargs={"fontsize": 8, "pad": 8},
            label_kwargs={"fontsize": 8},
            max_n_ticks=3,
            labelpad=0.25,
            fig=self.fig_corner,
        )
        self.fig_corner.subplots_adjust(
            left=0.14, bottom=0.14, right=0.98, top=0.88, wspace=0.25, hspace=0.25
        )
        self.canvas_corner.draw()

        # 3. Radial Velocity Fit Curve
        self.plot_initial_fit()

        # 4. Summary & Derived Physical Parameters
        self._populate_derived_results(flat_samples, free_params)

    def _populate_derived_results(
        self, flat_samples: np.ndarray, free_params: List[OrbitalParameter]
    ):
        free_index_map = {p.name: i for i, p in enumerate(free_params)}

        def get_samples_or_fixed(p_name: str):
            if p_name in free_index_map:
                return flat_samples[:, free_index_map[p_name]]
            return float(self._get_param(p_name).value)

        k1 = get_samples_or_fixed("K1")
        k2 = get_samples_or_fixed("K2")
        period = get_samples_or_fixed("P")
        ecc = get_samples_or_fixed("ecc")
        omg_deg = get_samples_or_fixed("omega")

        sys_name = self.txt_system_name.text().strip() or "Unnamed System"
        weight_note = (
            "Inverse-variance weighted (3-column RV files)."
            if (self.rv1_has_err and self.rv2_has_err)
            else "Equal-weight fit (at least one file has 2 columns without uncertainties)."
        )

        out = [
            f"System: {sys_name}",
            f"Weighting: {weight_note}",
            "Uncertainties correspond to 0.3% and 99.7% posterior percentiles (±3σ).\n",
            "===============================================================",
            "  FITTED ORBITAL PARAMETERS",
            "===============================================================",
        ]

        for param in self.parameters:
            disp_name = PARAM_RESULT_LABELS.get(param.name, param.name)
            status_tag = "" if param.vary else " [FIXED]"
            out.append(
                f"{disp_name:16s} = {param.value:10.5f}  -{param.low_err:8.5f}  +{param.high_err:8.5f}{status_tag}"
            )

            if param.name == "omega":
                if param.vary:
                    omg_rad_samples = omg_deg * np.pi / 180.0
                    q_rad = np.percentile(omg_rad_samples, [0.3, 50.0, 99.7])
                    err_rad = np.diff(q_rad)
                    val_rad, err_low_rad, err_high_rad = q_rad[1], err_rad[0], err_rad[1]
                else:
                    val_rad = float(param.value) * np.pi / 180.0
                    err_low_rad, err_high_rad = np.nan, np.nan

                out.append(
                    f"{'ω (rad)':16s} = {val_rad:10.5f}  -{err_low_rad:8.5f}  +{err_high_rad:8.5f}{status_tag}"
                )

        out.extend(
            [
                "\n===============================================================",
                "  DERIVED PHYSICAL PARAMETERS",
                "===============================================================",
            ]
        )

        def format_derived(label: str, sample_or_val) -> str:
            if isinstance(sample_or_val, np.ndarray):
                q_vals = np.percentile(sample_or_val, [0.3, 50.0, 99.7])
                med = q_vals[1]
                err_low, err_high = q_vals[1] - q_vals[0], q_vals[2] - q_vals[1]
            else:
                med = float(sample_or_val)
                err_low, err_high = 0.0, 0.0
            return f"{label:18s} = {med:10.5f}  -{err_low:8.5f}  +{err_high:8.5f}"

        q_samp = k1 / k2
        m1_samp = compute_msin3i(k1, k2, period, ecc, 1)
        m2_samp = compute_msin3i(k1, k2, period, ecc, 2)
        a1_samp = compute_asini_km(k1, k2, period, ecc, 1) / R_SUN_KM
        a2_samp = compute_asini_km(k1, k2, period, ecc, 2) / R_SUN_KM
        a_tot_samp = a1_samp + a2_samp

        out.append(format_derived("q (M₂/M₁)", q_samp))
        out.append(format_derived("M₁ sin³i (M☉)", m1_samp))
        out.append(format_derived("M₂ sin³i (M☉)", m2_samp))
        out.append(format_derived("a₁ sin i (R☉)", a1_samp))
        out.append(format_derived("a₂ sin i (R☉)", a2_samp))
        out.append(format_derived("a sin i (R☉)", a_tot_samp))
        out.append("===============================================================")

        self.txt_results.setText("\n".join(out))

    # --------------------------------------------------------------------------
    # SESSION SERIALIZATION (.keplermc)
    # --------------------------------------------------------------------------

    def save_session(self):
        self.read_param_table()
        sys_name = self.txt_system_name.text().strip() or "session"
        default_filename = f"{sys_name}{SESSION_EXT}"

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Analysis Session",
            default_filename,
            f"KeplerMC Session Files (*{SESSION_EXT});;All Files (*)",
        )
        if not file_path:
            return

        if not file_path.endswith(SESSION_EXT):
            file_path += SESSION_EXT

        payload = {
            "app": APP_NAME,
            "version": APP_VERSION,
            "system_name": sys_name,
            "rv1_path": self.rv1_path,
            "rv1_matrix": self.rv1_matrix,
            "rv1_has_err": self.rv1_has_err,
            "rv2_path": self.rv2_path,
            "rv2_matrix": self.rv2_matrix,
            "rv2_has_err": self.rv2_has_err,
            "params": [p.to_dict() for p in self.parameters],
            "walkers": self.spin_walkers.value(),
            "steps": self.spin_steps.value(),
            "discard": self.spin_discard.value(),
            "chain_samples": (
                self.saved_chain_samples.tolist() if self.saved_chain_samples is not None else None
            ),
            "custom_t0": self.custom_t0,
            "custom_t0_err": self.custom_t0_err,
            "custom_p": self.custom_p,
            "custom_p_err": self.custom_p_err,
        }

        try:
            with open(file_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=4)
            self.log(f"Session saved: {file_path}")
        except OSError as exc:
            QMessageBox.critical(self, "Save Error", f"Failed to save session:\n{exc}")

    def load_session(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Analysis Session",
            "",
            f"KeplerMC & Legacy Session Files (*{SESSION_EXT} *.orbirv *.rvfit);;All Files (*)",
        )
        if not file_path:
            return

        try:
            with open(file_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)

            if "system_name" in data:
                self.txt_system_name.setText(data["system_name"])

            param_map = {p.name: p for p in self.parameters}
            for item in data.get("params", []):
                name = item.get("name")
                if name in param_map:
                    param = param_map[name]
                    param.value = float(item["value"])

                    if "vary" in item:
                        param.vary = bool(item["vary"])
                    elif "fixed" in item:
                        param.vary = not bool(item["fixed"])

                    min_v = item["min"]
                    param.min_val = (
                        -np.inf if min_v == "-inf" else (np.inf if min_v == "inf" else float(min_v))
                    )

                    max_v = item["max"]
                    param.max_val = (
                        -np.inf if max_v == "-inf" else (np.inf if max_v == "inf" else float(max_v))
                    )

                    param.pos_width = float(item["pos_width"])
                    param.low_err = (
                        float(item["low_err"]) if item.get("low_err") is not None else np.nan
                    )
                    param.high_err = (
                        float(item["high_err"]) if item.get("high_err") is not None else np.nan
                    )

            self.spin_walkers.setValue(data.get("walkers", 25))
            steps = data.get("steps", 10000)
            self.spin_steps.setValue(steps)
            self.spin_discard.setValue(data.get("discard", int(steps * 0.20)))

            self.custom_t0 = data.get("custom_t0", 0.0)
            self.custom_t0_err = data.get("custom_t0_err", 0.0)
            self.custom_p = data.get("custom_p", 0.0)
            self.custom_p_err = data.get("custom_p_err", 0.0)

            # Backward-compatible loading across .keplermc, .orbirv, and .rvfit
            rv1_mat = data.get("rv1_matrix") or data.get("rv1_sep_matrix")
            rv2_mat = data.get("rv2_matrix") or data.get("rv2_sep_matrix")
            if rv1_mat is None and data.get("single_data_matrix") is not None:
                single_arr = np.array(data["single_data_matrix"], dtype=np.float64)
                rv1_mat = single_arr[:, [0, 1, 2]].tolist()
                rv2_mat = single_arr[:, [0, 3, 4]].tolist()

            if rv1_mat is not None:
                self.rv1_matrix = rv1_mat
                self.rv1_path = data.get("rv1_path") or data.get("rv1_sep_path", "")
                self.rv1_has_err = data.get("rv1_has_err", True)
                fn1 = os.path.basename(self.rv1_path) if self.rv1_path else "RV1 Data"
                self.lbl_rv1_status.setText(f"{fn1} ({len(self.rv1_matrix)} pts)")

            if rv2_mat is not None:
                self.rv2_matrix = rv2_mat
                self.rv2_path = data.get("rv2_path") or data.get("rv2_sep_path", "")
                self.rv2_has_err = data.get("rv2_has_err", True)
                fn2 = os.path.basename(self.rv2_path) if self.rv2_path else "RV2 Data"
                self.lbl_rv2_status.setText(f"{fn2} ({len(self.rv2_matrix)} pts)")

            self.populate_param_table()

            if data.get("chain_samples") is not None:
                self.saved_chain_samples = np.array(data["chain_samples"], dtype=np.float64)
                self.update_results_and_plots(self.spin_discard.value())
                self.progress_bar.setValue(100)
            elif self.rv1_matrix is not None and self.rv2_matrix is not None:
                self.plot_initial_fit()

            self.log(f"Session loaded successfully: {file_path}")
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Failed to load session:\n{exc}")


def main():
    app = QApplication(sys.argv)
    window = KeplerMCMainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
