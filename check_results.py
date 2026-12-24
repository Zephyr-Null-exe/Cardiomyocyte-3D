"""Check saved mesh volume series without rendering or raw recordings."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / 'output'


def check(folder, phases, expected):
    for tag, value in expected.items():
        with np.load(ROOT / folder / f'volumes_{tag}.npz') as data:
            v = data['volume']
        if v.size != phases or not np.isfinite(v).all() or v.min() <= 0:
            raise ValueError(f'Invalid volume series: {folder}/{tag}')
        contraction = 100 * np.ptp(v) / v.max()
        print(f'{tag:10} {phases} phases: {contraction:.2f}%')
        if abs(contraction - value) > 0.005:
            raise ValueError(f'Expected {value}% for the course dataset')


if __name__ == '__main__':
    check('meshes', 40, dict.fromkeys(('stretch', 'dome', 'ellipsoid'), 11.36))
    check('meshes_adult', 24, {'CTR': 4.61, 'ISO': 7.28, 'VERA': 0.63})
    check('adult64', 64, {'CTR': 4.61, 'ISO': 7.53, 'VERA': 0.63})
