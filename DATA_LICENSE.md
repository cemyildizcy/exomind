# Data & Code Licensing Policy

This repository (`cogmem-mcdm`) separates software source code licensing from third-party benchmark and derived evaluation dataset licensing:

## 1. Software & Library Code — MIT License
All original Python source code under `src/cogmem/`, test suites under `tests/`, and configuration/build scripts are licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

## 2. Derived Evaluation Files & Benchmarks — Dataset-Specific Licenses
Evaluation benchmarks and any derived evaluation splits, caches, or formatted transcripts produced from third-party datasets remain subject to their respective upstream licenses:

- **LoCoMo (Long-Term Conversational Memory) derived evaluation files**: Licensed under **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**. These files are restricted to non-commercial academic and research use only, with attribution to the original LoCoMo authors.
- **MSC (Multi-Session Chat) derived evaluation files**: Subject to the original ParlAI / Meta AI research license and dataset terms.
- **Turkish Rules (`tr_rules`) synthetic/curated benchmark**: Original research artifacts created for this TUBITAK 2209-A study; released under **CC BY 4.0** unless otherwise noted.

## 3. Model Weights
Pretrained embedding, NLI, and LLM weights (e.g., `BAAI/bge-m3`, `llama3:8b`, `qwen2.5:7b`) are not redistributed in this repository and remain subject to their respective model licenses.
