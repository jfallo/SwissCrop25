from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

root = Path('storage/baseline/cgdd_t3s')
anom_var = 'gdd_anom'
files = {'2023 (val)': 'val_res.npz', '2024 (test)': 'test_res.npz'}
seed_dirs = sorted(p for p in root.glob('seed*') if all((p / f).exists() for f in files.values()))
assert seed_dirs, f'No seed*/ results found in {root}'
runs = [{k: dict(np.load(d / f)) for k, f in files.items()} for d in seed_dirs]

# seeds must be scored on the same parcels, in the same order
for run in runs:
    for k in files:
        assert not np.isnan(run[k][anom_var]).any(), f'NaN anomaly in {k}'
        assert np.array_equal(run[k]['y'], runs[0][k]['y']), f'Labels differ between seeds in {k}'
        assert np.allclose(run[k][anom_var], runs[0][k][anom_var]), f'Anomalies differ between seeds in {k}'

n_bins, min_support, min_bin = 5, 20, 500
n_classes = int(max(max(d['y'].max(), d['pred'].max()) for run in runs for d in run.values())) + 1
edges = np.quantile(np.concatenate([d[anom_var] for d in runs[0].values()]),
                    np.linspace(0, 1, n_bins + 1))

cms = np.zeros((len(runs), len(files), n_bins, n_classes, n_classes), dtype=np.int64)
for r, run in enumerate(runs):
    for s, d in enumerate(run.values()):
        b = np.digitize(d[anom_var], edges[1:-1])
        for i in range(n_bins):
            m = b == i
            if m.any():
                cms[r, s, i] = confusion_matrix(d['y'][m], d['pred'][m], labels=range(n_classes))

support = cms[0].sum(axis=3)         # (split, bin, class), identical for all seeds
n = support.sum(axis=2)              # parcels per split and bin
valid = n >= min_bin
keep = (support[valid] >= min_support).all(axis=0)
assert keep.any(), 'No shared classes: use fewer bins or lower min_support'


def class_iou(cm):
    """IoU from confusion matrices shaped (..., class, class)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(axis=-1) + cm.sum(axis=-2) - tp
    return tp / np.maximum(union, 1e-12)


# reweight every bin to the same class mix (parcels per class over all bins and years)
mix = support.sum(axis=(0, 1))
cms_adj = cms / np.maximum(support, 1)[None, ..., None] * mix[:, None]

iou = class_iou(cms)                 # (seed, split, bin, class)
results = {'observed class mix': iou, 'fixed class mix': class_iou(cms_adj)}
miou = {k: np.where(valid, v[..., keep].mean(axis=-1), np.nan) for k, v in results.items()}
ddof = 1 if len(runs) > 1 else 0

pos = np.arange(n_bins)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, (title, values) in zip(axes, miou.items()):
    for s, name in enumerate(files):
        bars = ax.bar(pos + (s - 0.5) * 0.4, values.mean(axis=0)[s], 0.4, label=name,
                      yerr=values.std(axis=0, ddof=ddof)[s] if len(runs) > 1 else None, capsize=3)
        ax.bar_label(bars, labels=[f'n={c}' for c in n[s]], label_type='center', rotation=90, fontsize=7)
    ax.set_title(title)
    ax.set_xticks(pos, [f'{lo:.2f} to {hi:.2f}' for lo, hi in zip(edges[:-1], edges[1:])], rotation=30, ha='right')
    ax.set_xlabel(f'{anom_var} (degree-days per day)')
axes[0].set_ylabel(f'mIoU over {keep.sum()} shared classes')
axes[0].legend()
fig.tight_layout()
fig.savefig(f'miou_by_{anom_var}.png', dpi=200)

print(f'seeds ({len(runs)}): {[d.name for d in seed_dirs]}')
print(f'bin edges: {np.round(edges, 4)}')
print(f'shared classes ({keep.sum()}): {np.where(keep)[0].tolist()}')
print(f'dropped classes: {np.where(~keep)[0].tolist()}')

for s, name in enumerate(files):
    d = runs[0][name]
    print(f"\n{name}: {len(d['y'])} parcels, anomaly mean {d[anom_var].mean():.4f}, "
          f"min {d[anom_var].min():.4f}, max {d[anom_var].max():.4f}")
    for i in range(n_bins):
        stats = '  '.join(f'{k}: {v[:, s, i].mean():.4f} +/- {v[:, s, i].std(ddof=ddof):.4f}' for k, v in miou.items())
        print(f'  [{edges[i]:+.3f}, {edges[i+1]:+.3f}]  n={n[s, i]:>7}  mIoU {stats}')
        if valid[s, i]:
            print('    per-class IoU: ' + '  '.join(f'{c}:{iou[:, s, i, c].mean():.3f}' for c in np.where(keep)[0]))
            print('    per-class n:   ' + '  '.join(f'{c}:{support[s, i, c]}' for c in np.where(keep)[0]))