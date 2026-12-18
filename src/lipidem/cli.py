"""Command-line lipid matrix validation and core extraction."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from .core import CoreConfig, extract_core


def read_table(path, *, index=True):
    p = Path(path)
    if p.suffix.lower() in ('.xlsx', '.xlsm'):
        try:
            return pd.read_excel(p, index_col=0 if index else None,
                                 converters={0: lambda v: str(v).strip()} if index else None)
        except ImportError as e:
            raise ValueError('Excel support requires pip install "LipIdem[excel]"') from e
    sep = '\t' if p.suffix.lower() in ('.tsv', '.txt') else ','
    # Pandas otherwise silently renames duplicate headers, which alters targets.
    with p.open(encoding='utf-8-sig', newline='') as f:
        header = next(csv.reader(f, delimiter=sep))
    names = header[1:] if index else header
    if len(names) != len(set(names)):
        raise ValueError('Duplicate lipid column names in input file')
    return pd.read_csv(p, sep=sep, index_col=0 if index else None,
                       converters={0: lambda v: str(v).strip()} if index else None)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='lipidem', description='Input lipidomics + target name; output a stable co-varying lipid core.')
    parser.add_argument('--version', action='version', version='LipIdem 0.1.0')
    parser.add_argument('--input', required=True, help='CSV/TSV/XLSX, samples in rows and lipids in columns')
    parser.add_argument('--target', required=True, help='Exact target column name')
    parser.add_argument('--output', required=True, help='New output directory (existing directories are refused)')
    parser.add_argument('--scale', choices=['raw', 'log', 'standardized'], default='raw',
                        help='raw: natural log of positive measurements; log/standardized: use as supplied')
    parser.add_argument('--no-id', action='store_true', help='Input has no sample-ID column')
    parser.add_argument('--covariates', help='Optional CSV/TSV with matching sample IDs; every column is adjusted')
    parser.add_argument('--categorical', nargs='*', default=[], help='Categorical covariate column names')
    parser.add_argument('--annotations', help='Optional CSV/TSV containing Lipid and Annotation_group')
    parser.add_argument('--bootstrap', type=int, default=100)
    parser.add_argument('--inner-bootstrap', type=int, default=30)
    parser.add_argument('--reference-bootstrap', type=int, default=200)
    parser.add_argument('--threshold', type=float, default=.8)
    parser.add_argument('--structure-weight', type=float, default=2)
    parser.add_argument('--seed', type=int, default=61208)
    parser.add_argument('--neighbors', type=int, default=15)
    parser.add_argument('--minimum-community-size', type=int, default=5)
    parser.add_argument('--export-scores', action='store_true', help='Explicitly save sample-ID-level core scores')
    args = parser.parse_args(argv)
    try:
        output = Path(args.output)
        if output.exists():
            raise ValueError('Output directory already exists; choose a new path to preserve prior runs')
        matrix = read_table(args.input, index=not args.no_id)
        if matrix.index.has_duplicates or matrix.index.isna().any():
            raise ValueError('Sample IDs must be unique and nonmissing')
        if args.target not in matrix:
            raise ValueError(f'Target lipid not found: {args.target}')
        numeric = matrix.apply(pd.to_numeric, errors='coerce')
        invalid_text = matrix.notna() & numeric.isna()
        if invalid_text.any().any():
            raise ValueError('Nonnumeric lipid cells found; remove metadata columns or correct the input')
        n_initial = len(numeric)
        numeric = numeric.replace([np.inf, -np.inf], np.nan)
        if args.scale == 'raw':
            numeric = np.log(numeric.where(numeric > 0))
        cov = None
        if args.covariates:
            cov = read_table(args.covariates)
            if cov.index.has_duplicates:
                raise ValueError('Covariate sample IDs must be unique')
            cov = cov.reindex(numeric.index)
            numeric = numeric.loc[cov.notna().all(axis=1)]
        numeric = numeric.dropna(axis=0, how='any')
        if cov is not None:
            cov = cov.loc[numeric.index]
        overrides = None
        if args.annotations:
            ann = read_table(args.annotations, index=False)
            if not {'Lipid', 'Annotation_group'}.issubset(ann.columns):
                raise ValueError('Annotation file needs Lipid and Annotation_group columns')
            if ann.Lipid.duplicated().any() or ann[['Lipid', 'Annotation_group']].isna().any().any():
                raise ValueError('Annotation entries must be unique and nonmissing')
            overrides = dict(zip(ann.Lipid, ann.Annotation_group))
        cfg = CoreConfig(outer_bootstraps=args.bootstrap, inner_bootstraps=args.inner_bootstrap,
                         reference_bootstraps=args.reference_bootstrap, core_threshold=args.threshold,
                         structure_weight=args.structure_weight, neighbors=args.neighbors,
                         minimum_community_size=args.minimum_community_size, seed=args.seed)
        def progress(done, total):
            if done == 1 or done == total or done % 10 == 0:
                print(f'Core stability: {done}/{total}', file=sys.stderr)
        result = extract_core(numeric, args.target, config=cfg, covariates=cov,
                              categorical=args.categorical, annotation_groups=overrides, progress=progress)
        output.mkdir(parents=True)
        result.core.to_csv(output/'core.csv', index=False)
        result.stability.to_csv(output/'stability.csv', index=False)
        result.weights.to_csv(output/'weights.csv', index=False)
        if args.export_scores and result.scores is not None:
            result.scores.to_csv(output/'sample_scores.csv', index_label='SampleID')
        result.metadata.update(input_scale=args.scale, n_input_samples=n_initial,
                               n_samples_removed_incomplete=n_initial-len(numeric),
                               missing_policy='complete cases; no imputation',
                               input_sha256=hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
                               software={n: importlib.metadata.version(n) for n in
                                         ['numpy', 'pandas', 'scipy', 'networkx']},
                               sample_scores_exported=args.export_scores and result.scores is not None)
        (output/'run.json').write_text(json.dumps(result.metadata, indent=2, ensure_ascii=False))
        print(f"{result.metadata['status']}: {len(result.core)} fields, "
              f"{result.metadata['n_core_annotation_groups']} annotation groups. Results: {output}")
        return 0
    except (ValueError, OSError, KeyError) as e:
        print(f'LipIdem: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
