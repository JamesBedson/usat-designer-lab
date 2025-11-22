# USAT Designer Lab

This repository is an experimentation environment for the USAT Designer spatial audio toolkit. It relies on the following submodules:

* **usat_designer_common** – shared utilities for USAT Designer.
* **universal_transcoder** – The Universal Spatial Audio Transcoder library and algorithm.
* **randspk** – A library for generating random speaker layouts.

This README describes how to install, configure, and develop within the project.

---

## 🛠️ Installation

### 1. Clone the repo

```
git clone https://github.com/<your-org>/usat-designer-lab.git
cd usat-designer-lab
```

### 2. Initialize and update submodules

```
git submodule update --init --recursive
```

If you want the latest remote commits from all submodules:

```
git submodule update --remote --recursive
```

---

## Setup

* The project uses the modern PEP 517+ `pyproject.toml` build system and can be installed using pip.

Install the main package in editable mode:

```
pip install -e .
```

---

## Repository Structure (Overview)

```
usat-designer-lab/
├── external/                  # git submodules
│   ├── randspk
│   ├── usat-designer-common
│   └── universal_transcoder
├── src/
│   └── parameter_sampling/    # core lab code
├── docker/                    # docker entry points and cloud batch scripts
├── analysis/                  # notebooks and result files
├── config/                    # YAML configs
└── pyproject.toml
```

---

## 🧩 Troubleshooting

### Imports not resolving?

* Ensure no duplicate installs of any package (`pip show -f <package>`)
* Remove stray `__pycache__` directories
* If using VSCode, restart the language server or reload the window.

### Submodule not updating?

Run:

```
git submodule update --remote --recursive
```
---

---

## 📄 License


---
