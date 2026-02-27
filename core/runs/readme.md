# Runs Folder Documentation

This folder contains scripts intended for (1) submission and execution in the cloud, and (2) local runs. The structure is organized to support different use cases and workflows.

## Folder Structure

- **analysis/**
  - Scripts for exploratory data analysis, result inspection, and post-processing. These are typically used to interpret outputs from prediction runs and generate reports or visualizations.

- **archive/**
  - Deprecated or legacy scripts that are no longer actively maintained. These are kept for historical reference and may not be compatible with the current pipeline.

- **one_off/**
  - Scripts designed for single-use or ad-hoc tasks. These are not intended for repeated execution or long-term maintenance.

- **reusable/**
  - Well-maintained scripts intended for repeated use across multiple runs. This folder is the only one with backward compatibility support, ensuring that scripts here remain functional as the pipeline evolves.

## Usage Notes

- Only scripts in the `reusable` folder are guaranteed to maintain backward compatibility.
- Scripts in `analysis`, `archive`, and `one_off` may change or be removed without notice.
- When submitting new scripts, consider whether they are intended for repeated use (`reusable`) or are specific to a single analysis or experiment (`one_off` or `analysis`).
