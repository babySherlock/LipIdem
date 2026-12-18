"""Generate synthetic data only. No cohort measurements or identifiers."""
from pathlib import Path
import numpy as np
import pandas as pd


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(19)
    n = 120
    latent = rng.normal(size=(n, 3))
    names = ['PC(17:1_18:2)', 'PC(17:0_18:2)', 'PC(17:0_18:1)',
             'PC(15:0_20:4)', 'PC(33:2)', 'PC(35:3)', 'PC(O-35:4)',
             'PC(O-34:4)', 'TG(52:5) [NL-20:5]', 'TG(54:6) [NL-22:6]',
             'TG(54:6) [NL-20:5]', 'TG(56:7) [NL-22:6]',
             'Cer(d18:1/16:0)', 'Cer(d18:1/18:0)', 'SM(d18:1/16:0)',
             'SM(d18:1/18:0)', 'SM(d18:1/24:0)', 'CE(18:1)', 'CE(18:2)', 'CE(20:4)']
    group = np.array([0]*8 + [1]*4 + [2]*8)
    values = np.exp(3 + latent[:, group] + rng.normal(scale=.22, size=(n, len(names))))
    ids = [f'SIM_{i:03d}' for i in range(n)]
    pd.DataFrame(values, index=pd.Index(ids, name='SampleID'), columns=names).to_csv(folder/'lipids.csv')
    pd.DataFrame({'Sex': rng.choice(['F', 'M'], n), 'Age': rng.normal(30, 4, n)},
                 index=pd.Index(ids, name='SampleID')).to_csv(folder/'covariates.csv')


if __name__ == '__main__':
    generate(Path(__file__).parent)
