import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

root = 'storage/baseline/cgdd_t3s/seed42'
paths = {'2023 (val)': f'{root}/val_res.npz', '2024 (test)': f'{root}/test_res.npz'}
data = {k: np.load(p) for k, p in paths.items()}

n_bins, min_support, min_bin = 5, 20, 500
n_classes = int(max(max(d['y'].max(), d['pred'].max()) for d in data.values())) + 1
edges = np.quantile(np.concatenate([d['gdd_anom'] for d in data.values()]),
                    np.linspace(0, 1, n_bins + 1))
edges = np.linspace(0.13, 0.53, n_bins + 1)
cms = np.zeros((len(data), n_bins, n_classes, n_classes), dtype=int)
for s, d in enumerate(data.values()):
    b = np.digitize(d['gdd_anom'], edges) - 1
    for i in range(n_bins):
        m = b == i
        if m.any():
            cms[s, i] = confusion_matrix(d['y'][m], d['pred'][m], labels=range(n_classes))

support = cms.sum(axis=3)            # (split, bin, class)
n = support.sum(axis=2)              # parcels per split and bin
valid = n >= min_bin
keep = (support[valid] >= min_support).all(axis=0)
assert keep.any(), 'No shared classes: use fewer bins or lower min_support'

tp = np.diagonal(cms, axis1=2, axis2=3)
union = support + cms.sum(axis=2) - tp
iou = tp / np.maximum(union, 1)
miou = np.where(valid, iou[..., keep].mean(axis=2), np.nan)

pos = np.arange(n_bins)
for s, name in enumerate(data):
    bars = plt.bar(pos + (s - 0.5) * 0.4, miou[s], 0.4, label=name)
    plt.bar_label(bars, labels=[f'n={c}' for c in n[s]], fontsize=7)
plt.xticks(pos, [f'{lo:.2f} to {hi:.2f}' for lo, hi in zip(edges[:-1], edges[1:])])
plt.xlabel('GDD anomaly')
plt.ylabel(f'mIoU over {keep.sum()} shared classes')
plt.legend()
plt.tight_layout()
plt.savefig('miou_by_gdd_anom.png', dpi=200)

print(f'bin edges: {np.round(edges, 4)}')
print(f'shared classes ({keep.sum()}): {np.where(keep)[0].tolist()}')
print(f'dropped classes: {np.where(~keep)[0].tolist()}')

for s, name in enumerate(data):
    d = data[name]
    print(f"\n{name}: {len(d['y'])} parcels, anomaly mean {np.nanmean(d['gdd_anom']):.4f}, "
          f"min {np.nanmin(d['gdd_anom']):.4f}, max {np.nanmax(d['gdd_anom']):.4f}")
    for i in range(n_bins):
        print(f'  [{edges[i]:+.3f}, {edges[i+1]:+.3f}]  n={n[s, i]:>7}  mIoU={miou[s, i]:.4f}')
        if valid[i] if valid.ndim == 1 else valid[s, i]:
            print('    per-class IoU: ' + '  '.join(f'{c}:{iou[s, i, c]:.3f}' for c in np.where(keep)[0]))
            print('    per-class n:   ' + '  '.join(f'{c}:{support[s, i, c]}' for c in np.where(keep)[0]))
