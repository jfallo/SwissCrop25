import argparse, os, json, glob, warnings

from helpers import COLS, get_stats, latex_table

COL = {key: (label, precision, scale, highest_is_better) 
       for key, label, precision, scale, highest_is_better in COLS}
ORDER = ['doy', 'cgdd', 'doy_cgdd', 'cgdd_seasonal', 'doy_cgdd_seasonal']


def load_seeds(mod_dir):
    runs = {}
    for path in sorted(glob.glob(os.path.join(mod_dir, 'seed*', 'results.json'))):
        with open(path) as f:
            res = json.load(f)
        
        best = next((r for r in res.get('history', []) if r.get('epoch') == res.get('best_epoch')), None)
        eval_res = res.get('eval')
        if best is None or not eval_res:
            warnings.warn(f'skipping {path}: no best-epoch row or eval')
            continue
        
        runs[os.path.basename(os.path.dirname(path))] = (best, eval_res)
    
    return runs


def fmt(vals, precision, scale):
    mean, std = get_stats(vals)
    if mean is None:
        return '---'
    mean = f'{mean * scale:.{precision}f}'
    return mean if len(vals) < 2 else rf'{mean} $\pm$ {std * scale:.{precision}f}'


def metric_table(data, key):
    label, precision, scale, higher_is_better = COL[key]
    
    cells, val_means, target_means = {}, {}, {}
    for mod, runs in data.items():
        pairs = [(best[key], eval_res[key]) for best, eval_res in runs.values() 
                  if best.get(key) is not None and eval_res.get(key) is not None]
        val, target = [v for v, _ in pairs], [t for _, t in pairs]
        cells[mod] = (val, target, [t - v for v, t in pairs])
        if val:
            val_means[mod] = round(get_stats(val)[0] * scale, precision)
        if target:
            target_means[mod] = round(get_stats(target)[0] * scale, precision)

    compare = max if higher_is_better else min
    best_val = compare(val_means.values()) if val_means else None
    best_target = compare(target_means.values()) if target_means else None

    rows = []
    for mod, (val, target, diff) in cells.items():
        v_cell = fmt(val, precision, scale)
        if val_means.get(mod) == best_val:
            v_cell = rf'\textbf{{{v_cell}}}'
        t_cell = fmt(target, precision, scale)
        if target_means.get(mod) == best_target:
            t_cell = rf'\textbf{{{t_cell}}}'
        mean_diff = get_stats(diff)[0]
        diff_cell = '---' if mean_diff is None else f"{mean_diff * scale:+.{precision}f}"
        rows.append(' & '.join([mod.replace('_', r'\_'), v_cell, t_cell, diff_cell]) + r' \\')

    caption = (f'{label}: best val epoch vs. target.')
    
    return latex_table(['Modification', 'Best Val', 'Target', 'Diff'], rows, 'lrrrr', caption)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mods_dir', type= str, required= True)
    ap.add_argument('--metrics', nargs= '*', default= ['OA', 'OA_px', 'mIoU', 'mIoU_px', 'mF1', 'mF1_px'])
    args = ap.parse_args()

    mods = [dir for dir in os.listdir(args.mods_dir) if os.path.isdir(os.path.join(args.mods_dir, dir))]
    data = {mod: runs for mod in mods if (runs := load_seeds(os.path.join(args.mods_dir, mod)))}
    if not data:
        raise SystemExit(f'No results found in {args.mods_dir}')
    
    seed_sets = {mod: set(runs) for mod, runs in data.items()}
    if len({frozenset(seeds) for seeds in seed_sets.values()}) > 1:
        warnings.warn(f'Bad comparison, mods have different seed sets: {seed_sets}')

    body = '\n\n'.join(metric_table(data, metric) for metric in args.metrics)
    
    out_path = os.path.join(args.mods_dir, 'results_table.tex')
    with open(out_path, 'w') as f:
        f.write(body + '\n')




if __name__ == '__main__':
    main()