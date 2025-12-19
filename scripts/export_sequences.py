import os
import numpy as np
import pandas as pd

FEATURES_DIR = os.path.join('data', 'features')
EXPANDED_CSV = os.path.join(FEATURES_DIR, 'sequences_expanded.csv')
STATS_CSV = os.path.join(FEATURES_DIR, 'sequences_stats.csv')
SAMPLE_CSV = os.path.join(FEATURES_DIR, 'sequences_expanded_sample.csv')


def main():
    os.makedirs(FEATURES_DIR, exist_ok=True)

    seq_path = os.path.join(FEATURES_DIR, 'sequences.npy')
    targets_path = os.path.join(FEATURES_DIR, 'targets.npy')

    if not os.path.exists(seq_path):
        # try npz
        npz_path = os.path.join(FEATURES_DIR, 'sequences_targets.npz')
        if os.path.exists(npz_path):
            data = np.load(npz_path)
            sequences = data['sequences']
            targets = data['targets']
        else:
            raise FileNotFoundError('Cannot find sequences.npy or sequences_targets.npz in data/features')
    else:
        sequences = np.load(seq_path)
        if os.path.exists(targets_path):
            targets = np.load(targets_path)
        else:
            targets = None

    # sequences shape: (N, seq_len, feat_dim)
    if sequences.ndim != 3:
        raise ValueError(f'Expected sequences with shape (N, seq_len, feat_dim), got {sequences.shape}')

    N, L, F = sequences.shape

    # 1) Expanded CSV (flatten time and feature dims)
    # Column names: s{t}_f{j}
    cols = []
    for t in range(L):
        for j in range(F):
            cols.append(f's{t}_f{j}')

    expanded = sequences.reshape(N, L * F)
    df_exp = pd.DataFrame(expanded, columns=cols)
    if targets is not None:
        # if targets is (N, k) or (N,)
        targets = np.array(targets)
        if targets.ndim == 2:
            for i in range(targets.shape[1]):
                df_exp[f'target_{i}'] = targets[:, i]
        else:
            df_exp['target_0'] = targets

    df_exp.to_csv(EXPANDED_CSV, index=False)

    # save small sample first 20 rows for quick inspection
    df_exp.head(20).to_csv(SAMPLE_CSV, index=False)

    # 2) Stats CSV (per-sequence per-feature mean/std/min/max)
    stats = {}
    for j in range(F):
        feat = sequences[:, :, j]  # (N, L)
        stats[f'f{j}_mean'] = feat.mean(axis=1)
        stats[f'f{j}_std'] = feat.std(axis=1)
        stats[f'f{j}_min'] = feat.min(axis=1)
        stats[f'f{j}_max'] = feat.max(axis=1)

    df_stats = pd.DataFrame(stats)
    if targets is not None:
        if targets.ndim == 2:
            for i in range(targets.shape[1]):
                df_stats[f'target_{i}'] = targets[:, i]
        else:
            df_stats['target_0'] = targets

    df_stats.to_csv(STATS_CSV, index=False)

    print('Exported:')
    print(' -', EXPANDED_CSV)
    print(' -', SAMPLE_CSV)
    print(' -', STATS_CSV)


if __name__ == '__main__':
    main()
