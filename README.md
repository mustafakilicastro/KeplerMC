# KeplerMC

**KeplerMC** is an interactive PyQt5 graphical user interface for Keplerian orbital modeling and Bayesian Markov Chain Monte Carlo (MCMC) parameter estimation of double-lined spectroscopic binary (**SB2**) systems.

## Features

* **Flexible ASCII Data Input:** Loads separate radial velocity files for primary (`RV1`) and secondary (`RV2`) components. Supports both 3-column (`Time  RV  Error`) inverse-variance weighted fits and 2-column (`Time  RV`) unweighted fits seamlessly.
* **Keplerian Orbit & MCMC Sampling:** Fits orbital elements ($T_0, P, e, \omega, K_1, K_2, V_\gamma, \phi_{\text{shift}}$) using affine-invariant ensemble sampling via `emcee` with per-parameter `Free` toggles and custom prior bounds.
* **Interactive Visualization:** Generates phased radial velocity curves with $O - C$ residuals, walker parameter chains, and posterior `corner` plots.
* **Derived Physical Quantities:** Computes mass ratio ($q = M_2 / M_1$), projected masses ($M_{1,2} \sin^3 i$), and projected semi-major axes ($a_{1,2} \sin i, a \sin i$).
* **JKTABSDIM Integration & Session Persistence:** Saves full analysis states (`.keplermc`) and exports orbital parameters directly into `JKTABSDIM` `.in` format.

## Installation

1. Download `keplermc.py` into a local folder.
2. Open a terminal in that directory, create a Python virtual environment, and install the required dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy matplotlib PyQt5 emcee corner
```

## Usage

```bash
python3 keplermc.py
```

1. Enter a **System Name** (e.g., `HD 172167`) and load separate **RV1** and **RV2** ASCII files (`Time  RV` or `Time  RV  Error`).
2. Enter initial guesses, check **Free** for the parameters to be sampled in MCMC, and adjust prior bounds via **Edit Parameter Bounds**.
3. Click **Plot Model Curve** to verify the initial orbit, then click **Run MCMC** to sample the posterior distribution.
4. Review posterior intervals in **Corner Plot**, **Parameter Chains**, and **Results**, or export directly to **JKTABSDIM**.

## Acknowledgments

This tool was developed within the scope of observational and computational studies in stellar astrophysics. I am sincerely grateful to my professors and academic advisors for imparting the theoretical and observational foundations of spectroscopic binary systems, sharing their methodological expertise in orbital modeling, and providing continuous guidance and support throughout the development of this software.

## Development Note

> [!NOTE]
> Artificial intelligence tools were utilized during the development of this software for **bug fixing**, **code optimization**, and refining **UI visual elements** (such as the interface color palette and fonts). All underlying astrophysical models, statistical formulations, and scientific validations remain under the author's responsibility.
