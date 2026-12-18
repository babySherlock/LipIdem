import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from lipidem import CoreConfig, extract_core
from lipidem.core import annotate, structural_similarity, parse_lipid, annotation_group
from lipidem.cli import main, read_table


@pytest.fixture
def matrix():
    rng = np.random.default_rng(55)
    z = rng.normal(size=(90, 2))
    names = [f'PC({i}:1_18:2)' for i in range(14, 20)] + [f'TG({i}:4)' for i in range(48, 54)]
    x = z[:, [0]*6+[1]*6] + rng.normal(scale=.08, size=(90,12))
    return pd.DataFrame(x, columns=names)


def config(**kw):
    return CoreConfig(outer_bootstraps=10, inner_bootstraps=3,
                      reference_bootstraps=5, **kw)


def test_latent_core_and_reproducibility(matrix):
    a = extract_core(matrix, matrix.columns[0], config=config())
    b = extract_core(matrix, matrix.columns[0], config=config())
    assert set(a.core.Lipid) == set(matrix.columns[:6])
    pd.testing.assert_frame_equal(a.stability, b.stability)
    assert np.isclose(a.scores.std(ddof=1), 1)
    assert a.metadata['n_core_fields'] == 6
    assert 'Module' not in a.core.columns


def test_partial_chain_is_not_total_composition():
    x = parse_lipid('PC(15-MHDA_18:2)')
    assert x['TotalC'] is None and x['TotalDB'] is None
    assert x['Chains'] == ['18:2']
    assert parse_lipid('PC(17:1_18:2)')['TotalC'] == 35
    assert parse_lipid('PC(17:1_18:2)')['TotalDB'] == 3


def test_structure_formula_and_grouping():
    s = structural_similarity(annotate(['PC(17:1_18:2)', 'PC(17:0_18:2)']))
    assert np.isclose(s[0,1], .25+.15+.15*np.exp(-.5)+.1+.35/3)
    assert annotation_group('TG(54:6) [NL-20:5]') == annotation_group('TG(54:6) [NL-22:6]')
    assert annotation_group('PC(35:3)') != annotation_group('PC(17:1_18:2)')


def test_no_edges_is_not_a_fake_core(matrix):
    c = config(correlation_threshold=.99999)
    result = extract_core(matrix, matrix.columns[0], config=c)
    assert result.core.empty
    assert result.metadata['status'] == 'no_nontrivial_core'
    assert result.scores is None


def test_validation_and_constants(matrix):
    with pytest.raises(ValueError, match='Target lipid not found'):
        extract_core(matrix, 'absent', config=config())
    with pytest.raises(ValueError, match='required'):
        extract_core(matrix.head(5), matrix.columns[0], config=config())
    matrix['constant'] = 1
    result = extract_core(matrix, matrix.columns[0], config=config())
    assert result.metadata['excluded_constant_or_covariate_explained_fields'] == ['constant']
    with pytest.raises(ValueError, match='Target has no usable variation'):
        extract_core(matrix, 'constant', config=config())


def test_categorical_covariate_adjustment(matrix):
    rng = np.random.default_rng(1)
    cov = pd.DataFrame({'Group': rng.choice(['A','B','C'], len(matrix))}, index=matrix.index)
    result = extract_core(matrix, matrix.columns[0], config=config(), covariates=cov,
                          categorical=['Group'])
    assert result.metadata['categorical_covariates'] == ['Group']
    cov.iloc[0,0] = None
    with pytest.raises(ValueError, match='Missing covariates'):
        extract_core(matrix, matrix.columns[0], config=config(), covariates=cov)


def test_cli_raw_to_core_no_individual_export(tmp_path, matrix):
    p = tmp_path/'matrix.csv'
    np.exp(matrix).to_csv(p, index_label='SampleID')
    out = tmp_path/'run'
    assert main(['--input',str(p),'--target',matrix.columns[0],'--output',str(out),
                 '--bootstrap','5','--inner-bootstrap','2','--reference-bootstrap','3']) == 0
    assert (out/'core.csv').exists()
    assert (out/'run.json').exists()
    assert not (out/'sample_scores.csv').exists()
    assert main(['--input',str(p),'--target',matrix.columns[0],'--output',str(out)]) == 2


def test_duplicate_headers_are_rejected(tmp_path):
    p = tmp_path/'bad.csv';p.write_text('ID,PC(1:0),PC(1:0)\na,1,2\n')
    with pytest.raises(ValueError, match='Duplicate lipid'):
        read_table(p)


def test_invalid_text_does_not_silently_drop_everyone(tmp_path):
    p = tmp_path/'bad.csv';p.write_text('ID,PC(1:0),PC(2:0)\na,1,oops\n')
    assert main(['--input',str(p),'--target','PC(1:0)','--output',str(tmp_path/'r')]) == 2


@pytest.mark.parametrize('kw', [{'outer_bootstraps':0}, {'core_threshold':2},
                                  {'structure_weight':float('nan')}, {'neighbors':0}])
def test_invalid_config(kw):
    with pytest.raises(ValueError):
        CoreConfig(**kw)


def test_correlation_matches_direct_sum(matrix):
    from lipidem.core import correlation
    z = matrix.to_numpy(); c = correlation(z)
    zz = z-z.mean(axis=0); zz /= np.sqrt((zz*zz).sum(axis=0))
    expected = np.einsum('ki,kj->ij', zz, zz)
    np.testing.assert_allclose(c, expected, atol=1e-12)
    assert np.isfinite(c).all()


def test_opaque_feature_names_have_neutral_structure():
    ann = annotate(['lipid_001', 'lipid_002'])
    assert ann.Class.isna().all()
    np.testing.assert_allclose(structural_similarity(ann), .5)


def test_sample_ids_preserve_leading_zeroes(tmp_path):
    p = tmp_path/'ids.csv';p.write_text('SampleID,PC(1:0),PC(2:0)\n001,1,2\n010,2,3\n')
    assert read_table(p).index.tolist() == ['001', '010']
