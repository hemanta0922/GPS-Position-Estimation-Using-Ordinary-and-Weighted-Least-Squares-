"""GPS Position Estimation using Ordinary and Weighted Least Squares.

Educational simulation accompanying the project handout.

Requirements:
    Python 3.9+
    numpy
    matplotlib

Run:
    python gps_wls_project.py

The script creates a folder named ``gps_wls_outputs`` containing figures and CSV
files. It uses a simplified pseudorange model in ECEF coordinates; it is not a
production GPS receiver and does not model every real-world GPS error source.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# 1. PROJECT CONFIGURATION
# -----------------------------------------------------------------------------

RNG_SEED = 20261201
N_MONTE_CARLO = 500
MAX_ITERATIONS = 30
CONVERGENCE_TOLERANCE_M = 1e-4

EARTH_SEMI_MAJOR_AXIS_M = 6_378_137.0
EARTH_ECCENTRICITY_SQUARED = 6.69437999014e-3
GPS_SATELLITE_ORBIT_RADIUS_M = 26_560_000.0

# A convenient point on the Earth's surface, represented by geodetic
# latitude/longitude/height and converted to ECEF.
TRUE_LATITUDE_DEG = 35.0
TRUE_LONGITUDE_DEG = 30.0
TRUE_HEIGHT_M = 0.0
TRUE_CLOCK_BIAS_M = 75_000.0

# Eight satellites with varied azimuth/elevation angles (degrees).
# The first six are used for the handout's six-satellite unequal-noise example.
WELL_SPREAD_AZIMUTH_DEG = np.array([0, 70, 140, 210, 280, 330, 40, 190], dtype=float)
WELL_SPREAD_ELEVATION_DEG = np.array([25, 40, 55, 30, 65, 45, 20, 75], dtype=float)

# Unequal standard deviations based on the project's illustrative table.
SIGMAS_ALL_M = np.array([1, 2, 3, 5, 8, 10, 4, 6], dtype=float)

# Initial estimate is deliberately offset from the true receiver position.
INITIAL_POSITION_OFFSET_M = np.array([1_200.0, -900.0, 700.0])
INITIAL_CLOCK_BIAS_M = 0.0

OUTPUT_DIR = Path("gps_wls_outputs")


# -----------------------------------------------------------------------------
# 2. COORDINATE GEOMETRY: GEODETIC -> ECEF -> SATELLITE LOCATIONS
# -----------------------------------------------------------------------------

def geodetic_to_ecef(latitude_deg: float, longitude_deg: float, height_m: float) -> np.ndarray:
    """Convert geodetic latitude, longitude, height to WGS-84 ECEF metres."""
    lat = np.deg2rad(latitude_deg)
    lon = np.deg2rad(longitude_deg)
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    prime_vertical_radius = EARTH_SEMI_MAJOR_AXIS_M / np.sqrt(
        1.0 - EARTH_ECCENTRICITY_SQUARED * sin_lat**2
    )

    x = (prime_vertical_radius + height_m) * cos_lat * np.cos(lon)
    y = (prime_vertical_radius + height_m) * cos_lat * np.sin(lon)
    z = (prime_vertical_radius * (1.0 - EARTH_ECCENTRICITY_SQUARED) + height_m) * sin_lat
    return np.array([x, y, z], dtype=float)


def enu_to_ecef_rotation(latitude_deg: float, longitude_deg: float) -> np.ndarray:
    """Return a matrix whose columns are local East, North and Up in ECEF."""
    lat = np.deg2rad(latitude_deg)
    lon = np.deg2rad(longitude_deg)
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([
        -np.sin(lat) * np.cos(lon),
        -np.sin(lat) * np.sin(lon),
        np.cos(lat),
    ])
    up = np.array([
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat),
    ])
    return np.column_stack((east, north, up))


def make_satellite_geometry(
    receiver_ecef: np.ndarray,
    latitude_deg: float,
    longitude_deg: float,
    azimuth_deg: Iterable[float],
    elevation_deg: Iterable[float],
    orbit_radius_m: float = GPS_SATELLITE_ORBIT_RADIUS_M,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create satellite ECEF positions on an orbital sphere from local az/el.

    Azimuth is measured clockwise from local North. Each satellite is placed
    along the selected line of sight at the intersection with the orbital
    sphere centred at the Earth's centre.
    """
    azimuth_deg = np.asarray(list(azimuth_deg), dtype=float)
    elevation_deg = np.asarray(list(elevation_deg), dtype=float)
    if azimuth_deg.shape != elevation_deg.shape:
        raise ValueError("Azimuth and elevation arrays must have the same length.")
    if np.any(elevation_deg <= 0.0) or np.any(elevation_deg > 90.0):
        raise ValueError("All elevation angles must be in the interval (0, 90] degrees.")

    rotation = enu_to_ecef_rotation(latitude_deg, longitude_deg)
    satellites = []
    for az_deg, el_deg in zip(azimuth_deg, elevation_deg):
        az = np.deg2rad(az_deg)
        el = np.deg2rad(el_deg)
        # Local ENU line-of-sight unit vector.
        los_enu = np.array([
            np.cos(el) * np.sin(az),  # East
            np.cos(el) * np.cos(az),  # North
            np.sin(el),               # Up
        ])
        los_ecef = rotation @ los_enu
        los_ecef /= np.linalg.norm(los_ecef)

        # Solve ||receiver + t*LOS|| = orbit_radius for the positive t.
        projection = float(np.dot(receiver_ecef, los_ecef))
        discriminant = projection**2 + orbit_radius_m**2 - float(np.dot(receiver_ecef, receiver_ecef))
        if discriminant <= 0.0:
            raise ValueError("Satellite line of sight does not intersect the orbital sphere.")
        distance_to_satellite = -projection + np.sqrt(discriminant)
        satellite_ecef = receiver_ecef + distance_to_satellite * los_ecef
        satellites.append(satellite_ecef)

    satellites = np.asarray(satellites, dtype=float)
    return satellites, elevation_deg.copy()


# -----------------------------------------------------------------------------
# 3. GPS MEASUREMENT MODEL AND WEIGHT MATRIX
# -----------------------------------------------------------------------------

def predict_pseudoranges(
    receiver_ecef: np.ndarray,
    satellites_ecef: np.ndarray,
    clock_bias_m: float,
) -> np.ndarray:
    """Compute noise-free pseudoranges: geometric distance + clock bias."""
    geometric_ranges = np.linalg.norm(satellites_ecef - receiver_ecef[None, :], axis=1)
    return geometric_ranges + float(clock_bias_m)


def weights_from_sigmas(sigmas_m: np.ndarray) -> np.ndarray:
    """Build W = Sigma^-1 for independent errors with known standard deviations."""
    sigmas_m = np.asarray(sigmas_m, dtype=float)
    if sigmas_m.ndim != 1 or np.any(~np.isfinite(sigmas_m)) or np.any(sigmas_m <= 0.0):
        raise ValueError("Standard deviations must be a finite positive 1D array.")
    return np.diag(1.0 / sigmas_m**2)


def elevation_dependent_sigmas(elevation_deg: np.ndarray, sigma0_m: float = 2.0) -> np.ndarray:
    """Teaching model from the handout: sigma_i = sigma0 / sin(E_i)."""
    elevation_rad = np.deg2rad(np.asarray(elevation_deg, dtype=float))
    if sigma0_m <= 0 or np.any(elevation_rad <= 0):
        raise ValueError("sigma0 and all elevation angles must be positive.")
    return sigma0_m / np.sin(elevation_rad)


def generate_measurements(
    receiver_true: np.ndarray,
    satellites: np.ndarray,
    beta_true_m: float,
    sigmas_true_m: np.ndarray,
    rng: np.random.Generator,
    noise_model: str = "gaussian",
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate one set of noisy pseudoranges and return (observations, noise)."""
    sigmas_true_m = np.asarray(sigmas_true_m, dtype=float)
    ideal = predict_pseudoranges(receiver_true, satellites, beta_true_m)

    if noise_model == "gaussian":
        noise = rng.normal(loc=0.0, scale=sigmas_true_m)
    elif noise_model == "student_t":
        # Student-t with 3 degrees of freedom, rescaled to have variance sigma^2.
        degrees_of_freedom = 3
        unit_variance_t = rng.standard_t(degrees_of_freedom, size=len(sigmas_true_m))
        unit_variance_t /= np.sqrt(degrees_of_freedom / (degrees_of_freedom - 2.0))
        noise = unit_variance_t * sigmas_true_m
    else:
        raise ValueError("noise_model must be 'gaussian' or 'student_t'.")

    return ideal + noise, noise


# -----------------------------------------------------------------------------
# 4. ITERATIVE LINEARIZED OLS / WLS POSITION ESTIMATOR
# -----------------------------------------------------------------------------

def estimate_gps_position(
    satellites_ecef: np.ndarray,
    pseudoranges_m: np.ndarray,
    weight_matrix: np.ndarray,
    initial_position_ecef: np.ndarray,
    initial_clock_bias_m: float,
    tolerance_m: float = CONVERGENCE_TOLERANCE_M,
    max_iterations: int = MAX_ITERATIONS,
) -> Dict[str, object]:
    """Estimate [x, y, z, beta] by iterative linearized weighted least squares.

    At each iteration:
      1. Predict ranges using the current receiver estimate.
      2. Form misclosures = observed - predicted pseudoranges.
      3. Build H from line-of-sight unit vectors and a clock-bias column.
      4. Solve (H.T W H) delta = H.T W misclosure.
      5. Update receiver position and clock bias.
    """
    satellites_ecef = np.asarray(satellites_ecef, dtype=float)
    pseudoranges_m = np.asarray(pseudoranges_m, dtype=float)
    W = np.asarray(weight_matrix, dtype=float)
    n_satellites = satellites_ecef.shape[0]

    if n_satellites < 4:
        raise ValueError("At least four satellites are needed in this 3D + clock-bias model.")
    if satellites_ecef.shape != (n_satellites, 3):
        raise ValueError("Satellite coordinates must have shape (n_satellites, 3).")
    if pseudoranges_m.shape != (n_satellites,):
        raise ValueError("Pseudorange vector length must match satellite count.")
    if W.shape != (n_satellites, n_satellites):
        raise ValueError("Weight matrix shape must be (n_satellites, n_satellites).")

    theta = np.r_[np.asarray(initial_position_ecef, dtype=float), float(initial_clock_bias_m)]
    converged = False
    final_condition_number = np.nan
    final_H = None

    for iteration in range(1, max_iterations + 1):
        receiver_estimate = theta[:3]
        beta_estimate = theta[3]

        difference = receiver_estimate[None, :] - satellites_ecef
        ranges = np.linalg.norm(difference, axis=1)
        if np.any(ranges <= 0.0):
            raise FloatingPointError("Estimated receiver coincides with a satellite position.")

        # Each H row is [unit line-of-sight x, y, z components, 1 for beta].
        line_of_sight = difference / ranges[:, None]
        H = np.column_stack((line_of_sight, np.ones(n_satellites)))
        misclosure = pseudoranges_m - (ranges + beta_estimate)

        if np.linalg.matrix_rank(H) < 4:
            raise np.linalg.LinAlgError("Satellite geometry is rank-deficient: rank(H) < 4.")

        normal_matrix = H.T @ W @ H
        right_hand_side = H.T @ W @ misclosure
        final_condition_number = float(np.linalg.cond(normal_matrix))
        try:
            correction = np.linalg.solve(normal_matrix, right_hand_side)
        except np.linalg.LinAlgError:
            # Fallback for a numerically troublesome but not exactly singular case.
            correction = np.linalg.lstsq(normal_matrix, right_hand_side, rcond=None)[0]

        theta += correction
        final_H = H

        if np.linalg.norm(correction) < tolerance_m:
            converged = True
            break

    return {
        "position_ecef": theta[:3].copy(),
        "clock_bias_m": float(theta[3]),
        "iterations": iteration,
        "converged": converged,
        "condition_number": final_condition_number,
        "design_matrix": final_H,
    }


def initial_state(receiver_true: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return the common initial estimate for fair OLS/WLS comparisons."""
    return receiver_true + INITIAL_POSITION_OFFSET_M, INITIAL_CLOCK_BIAS_M


# -----------------------------------------------------------------------------
# 5. MONTE CARLO EXPERIMENTS AND ERROR METRICS
# -----------------------------------------------------------------------------

def error_metrics(errors_m: np.ndarray) -> Dict[str, float]:
    errors_m = np.asarray(errors_m, dtype=float)
    return {
        "mean_m": float(np.mean(errors_m)),
        "median_m": float(np.median(errors_m)),
        "std_m": float(np.std(errors_m, ddof=1)) if len(errors_m) > 1 else 0.0,
        "rmse_m": float(np.sqrt(np.mean(errors_m**2))),
    }


def monte_carlo_comparison(
    receiver_true: np.ndarray,
    satellites: np.ndarray,
    beta_true_m: float,
    sigmas_true_m: np.ndarray,
    sigmas_assumed_wls_m: np.ndarray,
    n_trials: int,
    rng: np.random.Generator,
    noise_model: str = "gaussian",
) -> Dict[str, object]:
    """Paired Monte Carlo: OLS and WLS receive exactly the same observations."""
    n_sat = len(sigmas_true_m)
    if satellites.shape[0] != n_sat or len(sigmas_assumed_wls_m) != n_sat:
        raise ValueError("Satellite count and sigma array lengths must agree.")

    W_ols = np.eye(n_sat)
    W_wls = weights_from_sigmas(sigmas_assumed_wls_m)
    start_position, start_beta = initial_state(receiver_true)

    errors_ols = np.empty(n_trials)
    errors_wls = np.empty(n_trials)
    converged_ols = 0
    converged_wls = 0

    for k in range(n_trials):
        # Crucial fairness condition: draw one noise realization, then give the
        # same pseudoranges to OLS and WLS.
        pseudoranges, _ = generate_measurements(
            receiver_true, satellites, beta_true_m, sigmas_true_m, rng, noise_model
        )
        result_ols = estimate_gps_position(
            satellites, pseudoranges, W_ols, start_position, start_beta
        )
        result_wls = estimate_gps_position(
            satellites, pseudoranges, W_wls, start_position, start_beta
        )

        errors_ols[k] = np.linalg.norm(result_ols["position_ecef"] - receiver_true)
        errors_wls[k] = np.linalg.norm(result_wls["position_ecef"] - receiver_true)
        converged_ols += int(result_ols["converged"])
        converged_wls += int(result_wls["converged"])

    return {
        "ols_errors": errors_ols,
        "wls_errors": errors_wls,
        "ols_metrics": error_metrics(errors_ols),
        "wls_metrics": error_metrics(errors_wls),
        "ols_convergence_rate": converged_ols / n_trials,
        "wls_convergence_rate": converged_wls / n_trials,
    }


def write_csv(path: Path, headers: Iterable[str], rows: Iterable[Iterable[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(headers))
        writer.writerows(rows)


def append_summary_rows(rows: list, case_name: str, result: Dict[str, object], methods=("OLS", "WLS")) -> None:
    for method in methods:
        metrics = result["ols_metrics"] if method == "OLS" else result["wls_metrics"]
        convergence = result["ols_convergence_rate"] if method == "OLS" else result["wls_convergence_rate"]
        rows.append([
            case_name, method, metrics["mean_m"], metrics["median_m"],
            metrics["std_m"], metrics["rmse_m"], convergence
        ])


# -----------------------------------------------------------------------------
# 6. VISUALIZATION
# -----------------------------------------------------------------------------

def plot_satellite_geometry(receiver: np.ndarray, satellites: np.ndarray, output_path: Path) -> None:
    """Plot receiver and satellites in ECEF kilometres."""
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Simple Earth sphere for geographic context.
    u = np.linspace(0, 2 * np.pi, 28)
    v = np.linspace(0, np.pi, 16)
    earth_radius_km = EARTH_SEMI_MAJOR_AXIS_M / 1000.0
    ex = earth_radius_km * np.outer(np.cos(u), np.sin(v))
    ey = earth_radius_km * np.outer(np.sin(u), np.sin(v))
    ez = earth_radius_km * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(ex, ey, ez, alpha=0.12, linewidth=0)

    sats_km = satellites / 1000.0
    receiver_km = receiver / 1000.0
    ax.scatter(sats_km[:, 0], sats_km[:, 1], sats_km[:, 2], marker="^", s=65, label="GPS satellites")
    ax.scatter(*receiver_km, marker="*", s=180, label="True receiver")
    for i, point in enumerate(sats_km):
        ax.text(point[0], point[1], point[2], f" S{i + 1}", fontsize=8)

    ax.set_title("Satellite geometry in Earth-Centred, Earth-Fixed (ECEF) coordinates")
    ax.set_xlabel("ECEF X (km)")
    ax.set_ylabel("ECEF Y (km)")
    ax.set_zlabel("ECEF Z (km)")
    ax.legend(loc="upper left")
    ax.set_box_aspect((1, 1, 1))
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_representative_estimates(
    receiver_true: np.ndarray,
    satellites: np.ndarray,
    pseudoranges: np.ndarray,
    sigmas: np.ndarray,
    output_path: Path,
) -> None:
    """Plot OLS/WLS estimate offsets relative to the true receiver (metres)."""
    n = len(sigmas)
    start_position, start_beta = initial_state(receiver_true)
    ols = estimate_gps_position(satellites, pseudoranges, np.eye(n), start_position, start_beta)
    wls = estimate_gps_position(satellites, pseudoranges, weights_from_sigmas(sigmas), start_position, start_beta)

    offsets = np.vstack([
        np.zeros(3),
        ols["position_ecef"] - receiver_true,
        wls["position_ecef"] - receiver_true,
    ])
    labels = ["True position", "OLS estimate", "WLS estimate"]

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(offsets[:, 0], offsets[:, 1], offsets[:, 2], s=[100, 70, 70], marker="o")
    for point, label in zip(offsets, labels):
        ax.text(point[0], point[1], point[2], " " + label, fontsize=9)
    for point in offsets[1:]:
        ax.plot([0, point[0]], [0, point[1]], [0, point[2]], linestyle="--", linewidth=1)
    ax.set_title("Representative position estimates relative to the true receiver")
    ax.set_xlabel("X error (m)")
    ax.set_ylabel("Y error (m)")
    ax.set_zlabel("Z error (m)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_error_histogram(result: Dict[str, object], output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(result["ols_errors"], bins=30, alpha=0.60, label="OLS")
    ax.hist(result["wls_errors"], bins=30, alpha=0.60, label="WLS")
    ax.set_title(title)
    ax.set_xlabel("3D position error (m)")
    ax.set_ylabel("Number of trials")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_rmse_bars(results: Dict[str, Dict[str, object]], output_path: Path) -> None:
    labels = list(results.keys())
    ols_values = [results[name]["ols_metrics"]["rmse_m"] for name in labels]
    wls_values = [results[name]["wls_metrics"]["rmse_m"] for name in labels]
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - width / 2, ols_values, width, label="OLS")
    ax.bar(x + width / 2, wls_values, width, label="WLS")
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylabel("3D position RMSE (m)")
    ax.set_title("OLS and WLS positioning performance across experiments")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_satellite_count(count_results: Dict[str, Dict[str, object]], geometry_results: Dict[str, Dict[str, object]], output_path: Path) -> None:
    labels = list(count_results.keys()) + list(geometry_results.keys())
    ols = [count_results[k]["ols_metrics"]["rmse_m"] for k in count_results]
    wls = [count_results[k]["wls_metrics"]["rmse_m"] for k in count_results]
    ols += [geometry_results[k]["ols_metrics"]["rmse_m"] for k in geometry_results]
    wls += [geometry_results[k]["wls_metrics"]["rmse_m"] for k in geometry_results]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - width / 2, ols, width, label="OLS")
    ax.bar(x + width / 2, wls, width, label="WLS")
    ax.set_xticks(x, labels)
    ax.set_ylabel("3D position RMSE (m)")
    ax.set_title("Effect of satellite count and satellite geometry")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 7. MAIN PROJECT EXPERIMENTS
# -----------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    receiver_true = geodetic_to_ecef(TRUE_LATITUDE_DEG, TRUE_LONGITUDE_DEG, TRUE_HEIGHT_M)
    satellites_8, elevations_8 = make_satellite_geometry(
        receiver_true,
        TRUE_LATITUDE_DEG,
        TRUE_LONGITUDE_DEG,
        WELL_SPREAD_AZIMUTH_DEG,
        WELL_SPREAD_ELEVATION_DEG,
    )

    print("\nGPS POSITION ESTIMATION USING OLS AND WLS")
    print("=" * 62)
    print(f"True receiver ECEF (m): {receiver_true}")
    print(f"True receiver clock bias beta (m): {TRUE_CLOCK_BIAS_M:.3f}")
    print(f"Satellite orbit radius (km): {GPS_SATELLITE_ORBIT_RADIUS_M / 1000:.1f}")
    print(f"Number of satellites in full geometry: {len(satellites_8)}")

    # Required geometry figure.
    plot_satellite_geometry(receiver_true, satellites_8, OUTPUT_DIR / "01_satellite_geometry_ecef.png")

    # Task 7.2: the handout's unequal-noise table, using six satellites.
    satellites_6 = satellites_8[:6]
    sigmas_6 = SIGMAS_ALL_M[:6]
    weights_6 = np.diag(1.0 / sigmas_6**2)
    write_csv(
        OUTPUT_DIR / "satellite_noise_and_weights.csv",
        ["satellite", "sigma_m", "variance_m2", "wls_weight_1_per_m2"],
        [[f"S{i+1}", s, s**2, 1.0 / s**2] for i, s in enumerate(sigmas_6)],
    )

    # Representative single run with paired observations.
    representative_rho, _ = generate_measurements(
        receiver_true, satellites_6, TRUE_CLOCK_BIAS_M, sigmas_6, rng
    )
    plot_representative_estimates(
        receiver_true, satellites_6, representative_rho, sigmas_6,
        OUTPUT_DIR / "02_representative_ols_wls_estimates.png",
    )

    summary_rows = []
    all_results: Dict[str, Dict[str, object]] = {}

    # Experiment 1: Equal noise -> WLS should be identical to OLS.
    equal_sigmas = np.full(6, 4.0)
    equal_rho, _ = generate_measurements(
        receiver_true, satellites_6, TRUE_CLOCK_BIAS_M, equal_sigmas, rng
    )
    start_pos, start_beta = initial_state(receiver_true)
    equal_ols = estimate_gps_position(satellites_6, equal_rho, np.eye(6), start_pos, start_beta)
    equal_wls = estimate_gps_position(
        satellites_6, equal_rho, weights_from_sigmas(equal_sigmas), start_pos, start_beta
    )
    equal_difference = np.linalg.norm(equal_ols["position_ecef"] - equal_wls["position_ecef"])
    print("\nExperiment 1 - Equal noise")
    print(f"OLS/WLS position difference: {equal_difference:.12e} m")
    print("Expected: approximately zero, because W = (1/16)I is a scalar multiple of I.")

    # Experiment 2: Unequal noise, same realization for OLS and WLS.
    unequal_result = monte_carlo_comparison(
        receiver_true, satellites_6, TRUE_CLOCK_BIAS_M, sigmas_6, sigmas_6,
        N_MONTE_CARLO, rng,
    )
    all_results["Unequal noise"] = unequal_result
    append_summary_rows(summary_rows, "Unequal noise", unequal_result)
    plot_error_histogram(
        unequal_result, OUTPUT_DIR / "03_unequal_noise_error_histogram.png",
        "Monte Carlo position errors: unequal measurement noise",
    )

    # Experiment 3: One poor measurement; the last satellite becomes very noisy.
    poor_sigmas = sigmas_6.copy()
    poor_sigmas[-1] = 100.0
    poor_result = monte_carlo_comparison(
        receiver_true, satellites_6, TRUE_CLOCK_BIAS_M, poor_sigmas, poor_sigmas,
        N_MONTE_CARLO, rng,
    )
    all_results["One poor measurement"] = poor_result
    append_summary_rows(summary_rows, "One poor measurement", poor_result)

    # Experiment 4: Satellite count: 4, 6, 8. Geometry must remain full-rank.
    count_results: Dict[str, Dict[str, object]] = {}
    for count in (4, 6, 8):
        case_name = f"{count} satellites"
        count_results[case_name] = monte_carlo_comparison(
            receiver_true,
            satellites_8[:count],
            TRUE_CLOCK_BIAS_M,
            SIGMAS_ALL_M[:count],
            SIGMAS_ALL_M[:count],
            N_MONTE_CARLO,
            rng,
        )
        append_summary_rows(summary_rows, case_name, count_results[case_name])

    # Experiment 5: Well-spread vs clustered satellite geometry, equal sigma
    # to isolate geometry rather than measurement-quality differences.
    clustered_az = np.array([8, 15, 22, 28, 35, 42, 18, 32], dtype=float)
    clustered_el = np.array([22, 28, 34, 40, 46, 52, 58, 64], dtype=float)
    clustered_sats, _ = make_satellite_geometry(
        receiver_true, TRUE_LATITUDE_DEG, TRUE_LONGITUDE_DEG, clustered_az, clustered_el
    )
    geometry_sigma = np.full(8, 4.0)
    geometry_results: Dict[str, Dict[str, object]] = {}
    geometry_results["Well-spread"] = monte_carlo_comparison(
        receiver_true, satellites_8, TRUE_CLOCK_BIAS_M, geometry_sigma, geometry_sigma,
        N_MONTE_CARLO, rng,
    )
    geometry_results["Clustered"] = monte_carlo_comparison(
        receiver_true, clustered_sats, TRUE_CLOCK_BIAS_M, geometry_sigma, geometry_sigma,
        N_MONTE_CARLO, rng,
    )
    for name, result in geometry_results.items():
        append_summary_rows(summary_rows, f"Geometry: {name}", result)

    # Experiment 6: Misspecified WLS weights (reverse the true sigma pattern).
    wrong_assumed_sigmas = sigmas_6[::-1].copy()
    wrong_weight_result = monte_carlo_comparison(
        receiver_true, satellites_6, TRUE_CLOCK_BIAS_M, sigmas_6, wrong_assumed_sigmas,
        N_MONTE_CARLO, rng,
    )
    append_summary_rows(summary_rows, "Incorrect WLS weights", wrong_weight_result)

    # Experiment 7 extension: heavy-tailed Student-t measurement errors.
    heavy_tail_result = monte_carlo_comparison(
        receiver_true, satellites_6, TRUE_CLOCK_BIAS_M, sigmas_6, sigmas_6,
        N_MONTE_CARLO, rng, noise_model="student_t",
    )
    append_summary_rows(summary_rows, "Heavy-tailed noise", heavy_tail_result)

    # Additional project model: elevation-dependent uncertainty from the handout.
    elevation_sigmas = elevation_dependent_sigmas(elevations_8, sigma0_m=2.0)
    elevation_result = monte_carlo_comparison(
        receiver_true, satellites_8, TRUE_CLOCK_BIAS_M, elevation_sigmas, elevation_sigmas,
        N_MONTE_CARLO, rng,
    )
    append_summary_rows(summary_rows, "Elevation-dependent noise", elevation_result)

    # Save figures comparing Monte Carlo error distributions and RMSE values.
    plot_error_histogram(
        unequal_result, OUTPUT_DIR / "04_unequal_noise_error_histogram_repeat.png",
        "Position error distribution over paired Monte Carlo trials",
    )
    plot_rmse_bars(
        {
            "Unequal noise": unequal_result,
            "Poor measurement": poor_result,
            "Incorrect weights": wrong_weight_result,
            "Heavy-tailed": heavy_tail_result,
            "Elevation model": elevation_result,
        },
        OUTPUT_DIR / "05_rmse_comparison.png",
    )
    plot_satellite_count(
        count_results, geometry_results, OUTPUT_DIR / "06_satellite_count_and_geometry.png"
    )

    write_csv(
        OUTPUT_DIR / "monte_carlo_summary.csv",
        ["experiment", "method", "mean_error_m", "median_error_m", "std_error_m", "rmse_m", "convergence_rate"],
        summary_rows,
    )

    # Save the paired baseline error values so the user can independently
    # calculate additional statistics or create further plots.
    write_csv(
        OUTPUT_DIR / "unequal_noise_trial_errors.csv",
        ["trial", "ols_position_error_m", "wls_position_error_m"],
        [[i + 1, a, b] for i, (a, b) in enumerate(zip(
            unequal_result["ols_errors"], unequal_result["wls_errors"]
        ))],
    )

    write_csv(
        OUTPUT_DIR / "elevation_dependent_weights.csv",
        ["satellite", "elevation_deg", "sigma_m", "variance_m2", "weight_1_per_m2"],
        [[f"S{i+1}", elevations_8[i], elevation_sigmas[i], elevation_sigmas[i]**2,
          1.0 / elevation_sigmas[i]**2] for i in range(8)],
    )

    # Read and print the most important summary results.
    print("\nMonte Carlo results (position error in metres)")
    print("-" * 62)
    for case_name, result in [
        ("Unequal noise", unequal_result),
        ("One poor measurement", poor_result),
        ("Incorrect WLS weights", wrong_weight_result),
        ("Heavy-tailed noise", heavy_tail_result),
        ("Elevation-dependent noise", elevation_result),
    ]:
        print(f"\n{case_name}")
        for method in ("OLS", "WLS"):
            metrics = result["ols_metrics"] if method == "OLS" else result["wls_metrics"]
            print(
                f"  {method}: mean={metrics['mean_m']:.3f}, "
                f"median={metrics['median_m']:.3f}, "
                f"std={metrics['std_m']:.3f}, RMSE={metrics['rmse_m']:.3f}"
            )

    print("\nSatellite-count experiment (RMSE in metres)")
    for name, result in count_results.items():
        print(
            f"  {name}: OLS={result['ols_metrics']['rmse_m']:.3f}, "
            f"WLS={result['wls_metrics']['rmse_m']:.3f}"
        )

    print("\nGeometry experiment (RMSE in metres)")
    for name, result in geometry_results.items():
        print(
            f"  {name}: OLS={result['ols_metrics']['rmse_m']:.3f}, "
            f"WLS={result['wls_metrics']['rmse_m']:.3f}"
        )

    print("\nFiles saved in:", OUTPUT_DIR.resolve())
    print("Important: interpret repeated-trial results, not a single lucky or unlucky run.")


if __name__ == "__main__":
    main()
