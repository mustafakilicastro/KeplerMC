# KeplerMC

**KeplerMC** is an interactive PyQt5 graphical user interface for Keplerian orbital modeling and Bayesian Markov Chain Monte Carlo (MCMC) parameter estimation of double-lined spectroscopic binary (**SB2**) systems.

## Features
- **Flexible ASCII Data Input:** Loads separate radial velocity files for primary (`RV1`) and secondary (`RV2`) components. Supports both 3-column (`Time  RV  Error`) inverse-variance weighted fits and 2-column (`Time  RV`) unweighted fits seamlessly.
- **Keplerian Orbit & MCMC Sampling:** Fits orbital elements ($T_0, P, e, \omega, K_1, K_2, V_\gamma, \phi_{\rm shift}$) using affine-invariant ensemble sampling via `emcee` with per-parameter `Free` toggles and custom prior bounds.
- **Interactive Visualization:** Generates phased radial velocity curves with $O - C$ residuals, walker parameter chains, and posterior `corner` plots.
- **Derived Physical Quantities:** Computes mass ratio ($q = M_2/M_1$), projected masses ($M_{1,2} \sin^3 i$), and projected semi-major axes ($a_{1,2} \sin i, a \sin i$).
- **JKTABSDIM Integration & Session Persistence:** Saves full analysis states (`.keplermc`) and exports orbital parameters directly into `JKTABSDIM` `.in` format.

## Installation

1. Download `keplermc.py` into a local folder.
2. Open a terminal in that directory, create a Python virtual environment, and install the required dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy matplotlib PyQt5 emcee corner




# Acknowledgments:
    Developed within the scope of observational and computational studies in
    stellar astrophysics. Sincere thanks to our professors and academic advisors
    for imparting the theoretical and observational foundations of spectroscopic
    binary systems and providing continuous methodological guidance.
