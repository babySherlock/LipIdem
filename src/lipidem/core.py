"""Annotation-aware covariance, channel balancing and target coassignment.

Internal communities are intermediate computations. Public output is the stable
core of one user-specified target, not a predetermined list of modules.
"""
from collections import Counter
from dataclasses import dataclass, asdict
import re
from typing import Callable, Optional

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import rankdata


@dataclass(frozen=True)
class CoreConfig:
    outer_bootstraps: int = 100
    inner_bootstraps: int = 30
    reference_bootstraps: int = 200
    core_threshold: float = .80
    correlation_threshold: float = .15
    neighbors: int = 15
    structure_weight: float = 2.0
    minimum_community_size: int = 5
    seed: int = 61208
    min_samples: int = 20

    def __post_init__(self):
        for name in ('outer_bootstraps', 'inner_bootstraps', 'reference_bootstraps',
                     'neighbors', 'minimum_community_size', 'min_samples'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not 0 < self.core_threshold <= 1:
            raise ValueError('core_threshold must be in (0, 1]')
        if not 0 < self.correlation_threshold < 1:
            raise ValueError('correlation_threshold must be in (0, 1)')
        if not np.isfinite(self.structure_weight) or self.structure_weight < 0:
            raise ValueError('structure_weight must be finite and nonnegative')


@dataclass
class CoreResult:
    core: pd.DataFrame
    stability: pd.DataFrame
    weights: pd.DataFrame
    scores: Optional[pd.Series]
    metadata: dict


def parse_lipid(name: str) -> dict:
    """Read only explicit structural information (v1.1 partial-chain rule)."""
    cl = name.split('(')[0].strip()
    unknown = dict(Class=cl, TotalC=None, TotalDB=None, Chains=[],
                   Resolution='unknown', Ether=None)
    if '(' not in name or ')' not in name:
        return {**unknown, 'Class': None}
    if name.count(')') > 1:
        return {**unknown, 'Resolution': 'ambiguous'}
    inside = name.split('(', 1)[1].split(')', 1)[0]
    chains = re.findall(r'(?:[dm])?(\d+):(\d+)', inside)
    if not chains:
        return unknown
    separated = '_' in inside or '/' in inside
    tokens = re.split(r'[_/]', inside) if separated else [inside]
    complete = all(re.fullmatch(r'(?:[dm])?\d+:\d+',
                   v.replace('P-', '').replace('O-', '')) for v in tokens)
    full = separated and len(chains) >= 2 and complete
    partial = separated and not complete
    c = sum(int(v[0]) for v in chains) if full else int(chains[0][0])
    db = sum(int(v[1]) for v in chains) if full else int(chains[0][1])
    nl = re.findall(r'NL-(\d+:\d+)', name)
    known = [':'.join(v) for v in chains] if full else nl
    if partial:
        c = db = None
        known = [':'.join(v) for v in chains]
    if len(chains) == 1 and cl in ('LPC', 'LPE', 'LPI', 'LPS', 'CE', 'AC', 'FA'):
        known = [':'.join(chains[0])]
        full = True
    return dict(Class=cl, TotalC=c, TotalDB=db, Chains=known,
                Resolution='chains' if full else ('partial_chain' if partial else
                           ('NL_partial' if nl else 'sum')),
                Ether='P' if 'P-' in inside else ('O' if 'O-' in inside else 'ester'))


def annotation_group(name: str) -> str:
    """Conservative default: merge sum-TG NL channels and position-only LPC/LPE.

    User-supplied Annotation_group overrides are supported for curated panels.
    Unknown/ambiguous names stay separate. Full molecular chains are not
    silently equated with total composition.
    """
    if name.startswith('TG(') and re.match(r'^TG\([OP-]*\d+:\d+\)', name):
        return name.split(')', 1)[0] + ')'
    if name.startswith(('LPC(', 'LPE(')):
        return re.sub(r'\s*\[sn[12]\]', '', name)
    return name


def annotate(names, overrides=None):
    rows = []
    overrides = {} if overrides is None else overrides
    for name in names:
        rows.append(dict(Lipid=name, Annotation_group=overrides.get(name, annotation_group(name)),
                         **parse_lipid(name)))
    out = pd.DataFrame(rows)
    out['Channel_count'] = out.Annotation_group.map(out.Annotation_group.value_counts())
    return out


def structural_similarity(annotations):
    p = len(annotations)
    s = np.zeros((p, p), float)
    rows = annotations.to_dict('records')
    for i, a in enumerate(rows):
        for j in range(i, p):
            b = rows[j]
            parts = []
            if a['Class'] is not None and b['Class'] is not None:
                parts.append((.25, float(a['Class'] == b['Class'])))
            for key, weight, scale in [('TotalC', .15, 4), ('TotalDB', .15, 2)]:
                if pd.notna(a[key]) and pd.notna(b[key]):
                    parts.append((weight, np.exp(-abs(a[key] - b[key]) / scale)))
            if a['Ether'] is not None and b['Ether'] is not None:
                parts.append((.10, float(a['Ether'] == b['Ether'])))
            aa, bb = Counter(a['Chains']), Counter(b['Chains'])
            if aa and bb:
                common, union = sum((aa & bb).values()), sum((aa | bb).values())
                if a['Resolution'] == b['Resolution'] == 'chains':
                    parts.append((.35, common / union))
                elif common:
                    parts.append((.175, common / min(sum(aa.values()), sum(bb.values()))))
            weight = sum(w for w, _ in parts)
            s[i, j] = s[j, i] = sum(w * v for w, v in parts) + .5 * (1 - weight)
    return s


def _finite_matmul(a, b):
    # Some macOS Accelerate builds leave floating-point status flags set after
    # BLAS calls with finite outputs. Validate the result explicitly rather than
    # accepting NaNs or relying solely on those platform-dependent flags.
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        value = a @ b
    if not np.isfinite(value).all():
        raise ValueError('Nonfinite matrix product; inspect input magnitude and covariates')
    return value


def rank_residuals(values, covariate_design):
    z = rankdata(values, axis=0, method='average')
    sd = z.std(axis=0, ddof=1)
    z = (z - z.mean(axis=0)) / np.where(sd > 0, sd, 1)
    return z - _finite_matmul(covariate_design, np.linalg.lstsq(covariate_design, z, rcond=None)[0])


def correlation(z):
    z = z - z.mean(axis=0)
    den = np.sqrt(np.sum(z * z, axis=0))
    z = z / np.where(den > 1e-12, den, 1)
    c = _finite_matmul(z.T, z)
    return np.clip((c + c.T) / 2, -1, 1)


def _network(z, similarity, channel_counts, cfg, bootstraps):
    p = z.shape[1]
    c = correlation(z)
    rng = np.random.default_rng(cfg.seed)
    freq = np.zeros((p, p), np.float32)
    for _ in range(bootstraps):
        freq += correlation(z[rng.integers(len(z), size=len(z))]) > cfg.correlation_threshold
    freq /= bootstraps
    w = np.maximum(c, 0) * freq * (1 + cfg.structure_weight * similarity) / (1 + cfg.structure_weight)
    w /= channel_counts[:, None] * channel_counts[None, :]
    w[c < cfg.correlation_threshold] = 0
    np.fill_diagonal(w, 0)
    k = min(cfg.neighbors, p - 1)
    near = np.argpartition(w, -k, axis=1)[:, -k:]
    mask = np.zeros((p, p), bool)
    mask[np.arange(p)[:, None], near] = True
    mask |= mask.T
    w *= mask
    labels = np.zeros(p, int)
    if not np.any(w):
        return labels
    graph = nx.from_numpy_array(w)
    communities = sorted(nx.community.louvain_communities(
        graph, weight='weight', resolution=1, seed=cfg.seed),
        key=lambda a: (-len(a), min(a)))
    for label, members in enumerate(communities, 1):
        if len(members) >= cfg.minimum_community_size:
            labels[list(members)] = label
    return labels


def _design(covariates, index, categorical):
    if covariates is None:
        return np.ones((len(index), 1))
    if not covariates.index.is_unique:
        raise ValueError('Covariate sample IDs must be unique')
    absent = [x for x in index if x not in covariates.index]
    if absent:
        raise ValueError(f'Covariate table is missing {len(absent)} lipid sample IDs')
    d = covariates.loc[index].copy()
    if d.isna().any().any():
        raise ValueError('Missing covariates must be removed before constructing the design')
    missing = set(categorical) - set(d.columns)
    if missing:
        raise ValueError(f'Unknown categorical covariates: {sorted(missing)}')
    d = pd.get_dummies(d, columns=list(categorical), drop_first=True, dtype=float)
    try:
        x = d.to_numpy(float)
    except (ValueError, TypeError) as e:
        raise ValueError('Mark text covariates as categorical') from e
    if not np.isfinite(x).all():
        raise ValueError('Covariates must be finite')
    return np.column_stack([np.ones(len(index)), x])


def extract_core(lipids: pd.DataFrame, target: str, *, config=None,
                 covariates=None, categorical=(), annotation_groups=None,
                 progress: Optional[Callable[[int, int], None]] = None) -> CoreResult:
    """Extract a core from an already transformed samples-by-lipids matrix.

    This API never logs or imputes inputs. CLI handles optional log conversion.
    All values must be finite; constant features are audited and excluded.
    Covariates are optional; no outcomes are required or consulted.
    """
    cfg = config or CoreConfig()
    if lipids.columns.has_duplicates or lipids.index.has_duplicates:
        raise ValueError('Lipid names and sample IDs must be unique')
    if target not in lipids.columns:
        raise ValueError(f'Target lipid not found: {target}')
    if len(lipids) < cfg.min_samples:
        raise ValueError(f'At least {cfg.min_samples} complete samples are required')
    try:
        raw = lipids.to_numpy(float)
    except (ValueError, TypeError) as e:
        raise ValueError('All lipid values must be numeric') from e
    if not np.isfinite(raw).all():
        raise ValueError('Lipid matrix contains missing or nonfinite values')
    design = _design(covariates, lipids.index, categorical)
    if len(lipids) - np.linalg.matrix_rank(design) < 5:
        raise ValueError('Too few residual degrees of freedom after covariate adjustment')
    sd = raw.std(axis=0, ddof=1)
    z = rank_residuals(raw, design)
    good = (sd > 1e-12) & (np.sum(z*z, axis=0) > 1e-12)
    names = list(lipids.columns)
    if not good[names.index(target)]:
        raise ValueError('Target has no usable variation after adjustment')
    excluded = [n for n, keep in zip(names, good) if not keep]
    names = [n for n, keep in zip(names, good) if keep]
    raw, z = raw[:, good], z[:, good]
    if len(names) < 2:
        raise ValueError('At least two variable lipid fields are required')
    if len(names) > 2000:
        raise ValueError('More than 2000 fields: subset the panel before dense covariance bootstrapping')
    unknown_overrides = set(annotation_groups or {}) - set(lipids.columns)
    if unknown_overrides:
        raise ValueError('Annotation overrides contain names absent from the lipid input')
    ann = annotate(names, annotation_groups)
    similarity = structural_similarity(ann)
    counts = ann.Channel_count.to_numpy(float)
    target_index = names.index(target)
    reference = _network(z, similarity, counts, cfg, cfg.reference_bootstraps)
    freq = np.zeros(len(names))
    for rep in range(cfg.outer_bootstraps):
        ix = np.random.default_rng(cfg.seed + 1000 + rep).integers(len(raw), size=len(raw))
        zz = rank_residuals(raw[ix], design[ix])
        labels = _network(zz, similarity, counts, cfg, cfg.inner_bootstraps)
        if labels[target_index] > 0:
            freq += labels == labels[target_index]
        if progress is not None:
            progress(rep + 1, cfg.outer_bootstraps)
    freq /= cfg.outer_bootstraps
    stability = ann.copy()
    stability['Coassignment_frequency'] = freq
    stability['In_reference_target_neighborhood'] = ((reference == reference[target_index]) &
                                                    (reference[target_index] > 0))
    stability['Is_target'] = stability.Lipid.eq(target)
    stability['In_core'] = freq >= cfg.core_threshold
    core = stability[stability.In_core].copy().sort_values(
        ['Coassignment_frequency', 'Lipid'], ascending=[False, True])
    weights = pd.DataFrame(columns=['Lipid', 'Weight', 'Center'])
    scores = None
    explained = None
    selected = np.flatnonzero(freq >= cfg.core_threshold)
    if len(selected) >= 2:
        tr = raw[:, selected]
        center, sd = tr.mean(axis=0), tr.std(axis=0, ddof=1)
        groups = ann.Annotation_group.to_numpy()[selected]
        c = Counter(groups)
        balance = np.array([1 / np.sqrt(c[g]) for g in groups])
        _, singular, vectors = np.linalg.svd((tr-center)/sd*balance, full_matrices=False)
        w = vectors[0] * balance / sd
        if w.sum() < 0:
            w = -w
        sc = (tr-center) @ w
        w /= sc.std(ddof=1)
        scores = pd.Series((tr-center) @ w, index=lipids.index, name='CoreScore')
        weights = pd.DataFrame(dict(Lipid=np.array(names)[selected], Weight=w, Center=center))
        explained = float(singular[0]**2 / np.sum(singular**2))
    metadata = dict(config=asdict(cfg), target=target, n_samples=len(raw),
                    n_input_fields=lipids.shape[1], n_analyzed_fields=len(names),
                    excluded_constant_or_covariate_explained_fields=excluded,
                    n_unparsed_structure_fields=int(ann.Resolution.eq('unknown').sum()),
                    n_core_fields=len(core), n_core_annotation_groups=core.Annotation_group.nunique(),
                    core_score_variance_explained=explained,
                    covariates=[] if covariates is None else list(covariates.columns),
                    categorical_covariates=list(categorical),
                    status='core_found' if len(core) >= 2 else 'no_nontrivial_core',
                    structure_weight_policy='fixed; not selected using any outcome',
                    frequency_meaning='target coassignment frequency, not a P value or pathway probability')
    return CoreResult(core, stability, weights, scores, metadata)
