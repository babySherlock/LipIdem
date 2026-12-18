# LipIdem

**脂质组表 + 一个目标脂质 → 稳定共变核心。**

LipIdem extracts a target-centered, annotation-aware stable lipid core. Internal graph communities are intermediate calculations; users receive the core directly. No BMI, exposure, GWAS or outcome data are needed. The number of returned lipids depends on the input; it is **not fixed at 17**.

## 安装

Python 3.9 or newer, on macOS, Linux or Windows:

```bash
python -m pip install git+https://github.com/babySherlock/LipIdem.git
```

For Excel input or development, clone this repository and install:

```bash
python -m pip install '.[excel]'
# or: python -m pip install '.[dev,excel]'
```

## 一条命令输出核心

```bash
lipidem --input lipids.csv --target 'PC(17:1_18:2)' --output results/run1
```

Default input is **positive raw abundance**; the program takes a natural logarithm. If your table is already log-transformed or standardized, explicitly select the correct scale:

```bash
lipidem --input lipids.tsv --scale standardized \
  --target 'PC(17:1_18:2)' --output results/run2
```

No second log transformation is applied for `log` or `standardized`.

## 输入格式

Rows are samples; columns are lipids. The first column contains unique sample IDs. CSV, TSV and XLSX are supported. Use `--no-id` when no sample-ID column exists.

```csv
SampleID,PC(17:1_18:2),PC(17:0_18:2),PC(15:0_20:4),TG(54:6) [NL-22:6]
EXAMPLE_1,2.1,1.8,3.2,4.0
EXAMPLE_2,2.8,2.3,4.0,3.1
EXAMPLE_3,1.9,1.5,2.7,4.5
```

The three rows illustrate formatting only; at least 20 complete samples are required. Real analyses should have enough samples for reliable resampling. Metadata columns belong in a separate optional covariate table, not the lipid matrix.

### 缺失值

- Default: complete cases across the supplied lipid fields and covariates; **no imputation**.
- In raw mode, nonpositive values are invalid and become missing before logging.
- Valid negative values in already transformed inputs are retained.
- Constant or covariate-explained fields are excluded and listed in `run.json`. A constant target is an error.
- Nonnumeric cells, duplicate IDs/names, and too few complete samples produce explicit errors.
- Laboratory-specific missing codes (e.g. 8888) **must be converted to missing before input**. The tool cannot infer study-specific codes.
- Only lipid measurements should be supplied. Normalization/batch correction, where appropriate, belongs in upstream preprocessing; no hidden batch correction is performed.

### 可选：调整协变量

```bash
lipidem --input lipids.csv --target 'PC(17:1_18:2)' \
  --covariates covariates.csv --categorical Sex Ethnicity \
  --output results/adjusted
```

Covariate table: first column is the matching sample ID; all other columns are adjusted. Mark categorical columns explicitly. Without a covariate file, the tool does not assume sex or ethnicity values. Scores are based on the original transformed lipid values; covariate residuals are used for core discovery.

### 可选：指定注释组

```csv
Lipid,Annotation_group
TG(54:6) [NL-22:6],TG(54:6)
TG(54:6) [NL-20:5],TG(54:6)
PC(33:0) (a),PC(33:0)
PC(33:0) (b),PC(33:0)
```

```bash
lipidem --input lipids.csv --target 'PC(17:1_18:2)' \
  --annotations annotation_groups.csv --output results/curated
```

Overrides can cover some or all fields. With no override, the parser conservatively merges sum-TG NL channels and position-only LPC/LPE names; other names remain distinct. Curated group IDs are recommended for complex panels. Chain-resolved molecules are never automatically equated with sum compositions.

## 输出

| File | Contents |
|---|---|
| `core.csv` | Selected lipid fields, annotation groups, structural information and coassignment frequencies |
| `stability.csv` | All tested fields, including those outside the core |
| `weights.csv` | Frozen PCA center and effective loading for each core lipid |
| `run.json` | Parameters, retained/excluded counts, constant fields, software versions, input checksum and status |
| `sample_scores.csv` | Only with explicit `--export-scores`; contains sample IDs |

The tool never returns individual sample scores to a network service. There is no upload or telemetry. Default files contain no sample-ID-level scores. Existing output directories are refused to protect prior runs.

A result may be empty or contain only the target; `status=no_nontrivial_core` makes this explicit. The target's association with itself is definitional, not evidence for a biological pathway. A coassignment frequency is **not a P value, q value or probability of pathway membership**.

## 算法逻辑

1. Rank each lipid within the fitting samples and standardize the ranks. Residualize against optional covariates and compute residual correlations.
2. Compare explicit class, total carbon, double bonds, linkage and known chains. Weights: 0.25, 0.15, 0.15, 0.10 and 0.35. Partial-chain evidence uses reduced weight; unknown structure is neutral. `PC(15-MHDA_18:2)` does not become total carbon 18.
3. Bootstrap samples internally to measure how often each correlation exceeds 0.15.
4. Weight positive correlations by edge stability, structural similarity and inverse annotation-channel counts. Retain the union of the 15 strongest neighbors of each field; split the graph internally with Louvain.
5. In 100 outer sample bootstraps, redo rank conversion, covariate adjustment and the network. Return fields coassigned with the target in at least 80% of repetitions.
6. If at least two fields qualify, calculate a channel-balanced PC1 score, oriented by positive summed effective loadings, never by an outcome.

Default edge weight before thresholding and neighbor selection:

```text
W(i,j) = max(r(i,j),0) × edge_stability(i,j)
         × (1 + lambda × structure_similarity(i,j)) / (1 + lambda)
         / (panel_channels(i) × panel_channels(j))
```

Defaults: lambda=2, correlation threshold=0.15, 15-neighbor union, minimum internal community size=5, 100 outer bootstraps, 30 inner bootstraps, 200 reference bootstraps, core frequency=0.80, seed=61208. Negative covariance is outside this implementation's positive-core definition.

The fixed lambda=2 carries forward the reference v1.1 setting; it is not automatically tuned on new data and is not universally optimal. The prior study's discovery/validation tuning, BMI regression, random-set comparisons and WGCNA benchmark are separate research analyses and are not silently executed here. Reproducing a prior cohort's exact core requires its same curated annotation groups, samples, preprocessing, covariates and software environment. The core is an association construct, not a causal pathway or activation score.

## 模拟示例

All bundled samples are synthetic and labeled `SIM_*`.

```bash
python examples/generate_demo.py
lipidem --input examples/lipids.csv --target 'PC(17:1_18:2)' \
  --output results/demo
```

For a quick interface check only (not final stability analysis):

```bash
lipidem --input examples/lipids.csv --target 'PC(17:1_18:2)' \
  --bootstrap 10 --inner-bootstrap 3 --reference-bootstrap 5 \
  --output results/quick
```

## Python API

```python
import numpy as np
import pandas as pd
from lipidem import extract_core, CoreConfig

raw = pd.read_csv('lipids.csv', index_col=0)
x = np.log(raw.where(raw > 0)).dropna()
result = extract_core(x, 'PC(17:1_18:2)', config=CoreConfig())
print(result.core[['Lipid', 'Coassignment_frequency']])
```

The API accepts **already transformed, finite** data. It neither logs nor imputes. Optional `covariates`, `categorical` and `annotation_groups` arguments match the CLI behavior.

To apply saved weights to new, identically processed data, align the `Lipid` columns in `weights.csv` and compute `sum((value - Center) * Weight)`. Do not refit weights in a validation dataset. PCA variance explained describes lipid variation, not outcome variance explained.

## 测试

```bash
python -m pip install '.[dev,excel]'
python -m pytest
python -m build
```

Tests cover recovery of a synthetic latent core, reproducibility, partial structural annotations, channel grouping, categorical covariates, empty-core behavior, invalid inputs, and CLI output/privacy behavior.

## 来源与使用

Refactored from the author's annotation-aware lipid covariance research implementation (v1.1). It combines established rank regression, graph weighting, Louvain communities, bootstrap coassignment and PCA. No claim of a new statistical principle, universal superiority over WGCNA, or clinical validity is made.

No cohort records, private server paths, credentials, outcome data, GWAS results or patient identifiers are bundled. A data-derived core is not automatically a functionally activated pathway.
