# Experimental Data and Quantitative Analysis

This directory contains the experimental datasets and the two Python scripts used to conduct the quantitative analysis.

## Directory Contents

| File | Description |
|---|---|
| `data.json` | JSON file containing the experimental data collected from all participants. |
| `teststat.py` | Performs statistical analyses and generates LaTeX tables for the different participant datasets. |
| `plot_wps.py` | Generates plots visualizing the experimental results of the participants. |

The comprehensive quantitative analysis presented in the project documentation is based on these datasets and scripts.

## Requirements

Make sure Python 3 is installed on your system, along with the following dependencies:

- NumPy
- SciPy
- Statsmodels
- Matplotlib

You can install all the required dependencies using:

```bash
python3 -m pip install numpy scipy statsmodels matplotlib
```

The other imported modules (`argparse`, `json`, `unicodedata`, and `pathlib`) are part of the Python standard library and do not require additional installation.

## Usage

Run the following commands from the current directory.

### Statistical Analysis

To perform the statistical analysis and generate the LaTeX tables:

```bash
python3 teststat.py
```

### Data Visualization

To generate the plots of the participants' experimental results:

```bash
python3 plot_wps.py
```

## Use of AI 

The analysis scripts were mostly genereted using openai "chatgpt" but were checked attentivly and are scientificaly valid.

## Reproducibility

The provided datasets and scripts allow readers to reproduce the quantitative analysis presented in the project documentation.
