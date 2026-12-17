# GPS Position Estimation: OLS vs. WLS

A simulation and analysis project comparing **Ordinary Least Squares (OLS)** and **Weighted Least Squares (WLS)** for GPS receiver position estimation using pseudorange measurements. The repository includes a Python simulation script, an interactive HTML simulator, generated plots and CSV datasets, and full project reports.

## Features

- **OLS vs. WLS Estimation:** Compares unweighted and weighted least-squares solutions in Earth-Centered, Earth-Fixed (ECEF) coordinates.
- **Interactive Web Simulator:** Standalone HTML file (`GPS Position Estimation_ OLS vs WLS Simulator.html`) for exploring GPS position estimation directly in the browser.
- **Monte Carlo Simulation & Error Analysis:** Evaluates estimation accuracy under unequal satellite noise using repeated trials, error histograms, and RMSE comparisons.
- **Elevation-Dependent Weighting & Geometry Analysis:** Examines how satellite noise, weighting schemes, satellite count, and geometry affect positioning error.
- **Reports & Documentation:** Includes formatted project reports in DOCX and PDF formats alongside a plain-text overview[cite: 1].

## Repository Structure

```text
Project/
├── gps_wls_project.py                                # Main Python simulation & analysis script
├── GPS Position Estimation_ OLS vs WLS Simulator.html # Interactive browser-based simulator
├── GPS_WLS_Project_Report.docx                       # Full project report (Word)
├── GPS_WLS_Project_Report.pdf                        # Full project report (PDF)
├── Project.pdf                                       # Project PDF document
├── README_GPS_WLS.txt                                # Original text README
└── gps_wls_outputs/                                  # Generated figures and CSV results
    ├── 01_satellite_geometry_ecef.png                # Satellite geometry visualization (ECEF)
    ├── 02_representative_ols_wls_estimates.png       # Representative OLS vs. WLS estimates
    ├── 03_unequal_noise_error_histogram.png          # Error histogram (unequal noise)
    ├── 04_unequal_noise_error_histogram_repeat.png   # Error histogram (repeat run)
    ├── 05_rmse_comparison.png                        # RMSE comparison between methods
    ├── 06_satellite_count_and_geometry.png           # Effect of satellite count & geometry
    ├── elevation_dependent_weights.csv               # Elevation-dependent weighting data
    ├── monte_carlo_summary.csv                       # Summary metrics from Monte Carlo runs
    ├── satellite_noise_and_weights.csv               # Satellite noise levels and assigned weights
    └── unequal_noise_trial_errors.csv                # Per-trial errors under unequal noise
