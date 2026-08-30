# topical-qsar-admet
Python dashboard for automated HPLC baseline correction, peak deconvolution, and ICH Q2 analytical method validation.
# 🧬 Enterprise Topical QSAR & ADMET Platform

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)

An elite computational chemistry platform engineered for pharmaceutical and cosmeceutical formulation R&D. This application maps molecular topology directly to physical formulation requirements, automating API screening, 3D conformer generation, and structural similarity targeting. 

By running `tree_method='hist'`, the underlying XGBoost regressors are configured to hook into `LD_LIBRARY_PATH` CUDA 12.8/13.3 environments, enabling GPU-accelerated batch processing. Once an API library clears this ADMET pipeline, lead candidates are perfectly primed for downstream target-based molecular docking using programs like Gnina, or complex binding simulations via UCSF MODELLER.

## 💡 Industrial Architecture & Capabilities
*   **Morgan Fingerprint (Tanimoto) Lead Optimization:** High-Throughput Screening (HTS) allows chemists to define a reference scaffold and automatically sort massive CSV libraries by structural Tanimoto similarity to discover novel, unpatented alternatives.
*   **Interactive 3D VdW Surface Rendering:** Employs the `ETKDG` algorithm to generate and dynamically render 3D structural conformers wrapped in a solvent-accessible Van der Waals (VdW) surface via `py3Dmol`.
*   **Lipinski & QED Drug-Likeness:** Replaces binary rules with continuous Quantitative Estimate of Drug-Likeness (QED) scoring alongside strict Lipinski Rule of 5 (Ro5) violation counters.
*   **Automated Excipient Recommender:** Bridges computational modeling with wet-lab formulation by analyzing partition coefficients (LogP) and theoretical aqueous solubility (LogS) to recommend optimal delivery vehicles.
*   **Visual Toxicophore Highlighting:** Employs RDKit SMARTS-pattern matching to flag skin sensitizers and reactive functional groups (e.g., epoxides, Michael acceptors).

## 🚀 Deployment Operations

**1. Clone the repository**
```bash
git clone https://github.com/Arashka-Ch/topical-qsar-admet.git
cd topical-qsar-admet
```

**2. Provision the Environment**
```bash
mamba create -n qsar_env python=3.10 -y
mamba activate qsar_env
pip install -r requirements.txt
```

**3. Launch the Application**
```bash
streamlit run app.py
```
