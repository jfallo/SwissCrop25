import argparse, os, json, glob
from collections import defaultdict

from helpers import COLS, get_stats, latex_table


def load_res(res_dir):
    seed_dirs = sorted(glob.glob(os.path.join(res_dir, 'seed*')))
    if not seed_dirs:
        raise FileNotFoundError(f"No seeds found in {res_dir}.")

    results = []
    for seed_dir in seed_dirs:
        res_path = os.path.join(seed_dir, 'results.json')
        if not os.path.exists(res_path):
            print(f"Warning: {res_path} not found.")
        else:
            with open(res_path) as f: results.append(json.load(f))
    if not results:
        raise FileNotFoundError(f"No results.json found in {res_dir}.")

    # aggregate history per epoch across seeds
    epoch_rows = defaultdict(list)
    for res in results:
        for row in res.get('history', []):
            epoch_rows[row['epoch']].append(row)

    history = []
    for epoch in sorted(epoch_rows):
        rows = epoch_rows[epoch]
        agg = {'epoch': epoch, 'n_seeds': len(rows)}
        for key, *_ in COLS:
            mean, std = get_stats([row.get(key) for row in rows])
            agg[key] = mean
            agg[f'{key}_std'] = std
        history.append(agg)

    # aggregate final eval metrics across seeds
    eval_res = {}
    eval_keys = set().union(*(res.get('eval', {}) for res in results))
    for key in eval_keys:
        mean, std = get_stats([res.get('eval', {}).get(key) for res in results])
        eval_res[key] = mean
        eval_res[f'{key}_std'] = std

    best_rows = []
    for res in results:
        row = next((r for r in res.get('history', []) if r.get('epoch') == res.get('best_epoch')), None)
        if row is not None:
            best_rows.append(row)

    best = {}
    for key, *_ in COLS:
        mean, std = get_stats([r.get(key) for r in best_rows])
        best[key], best[f'{key}_std'] = mean, std

    return {
        'history': history,
        'best_val': best,
        'eval': eval_res,
        'n_seeds': len(results),
    }


def fmt(row, key, precision, scale):
    mean = row.get(key)
    if mean is None:
        return '---'
    std = row.get(f'{key}_std') or 0.0
    return f'{mean * scale:.{precision}f} $\\pm$ {std * scale:.{precision}f}'


def get_best(rows):
    best = {}
    for key, _, precision, scale, higher in COLS:
        vals = [round(row[key] * scale, precision)
                for row in rows if row.get(key) is not None]
        if vals:
            best[key] = max(vals) if higher else min(vals)
    return best


def generate_history_table(res):
    history = res.get('history', [])
    if not history:
        return ''

    best = get_best(history)
    headers = ['Epoch'] + [label for _, label, *_ in COLS]

    rows = []
    for row in history:
        cells = [str(row.get('epoch', '---'))]
        for key, _, precision, scale, _ in COLS:
            cell = fmt(row, key, precision, scale)
            val = row.get(key)
            if val is not None and round(val * scale, precision) == best.get(key):
                cell = rf"\textbf{{{cell}}}"
            cells.append(cell)
        rows.append(" & ".join(cells) + r" \\")

    return latex_table(headers, rows, 'r' * len(headers), "Training history.")


def generate_final_table(res):
    best_val = res.get('best_val', {})
    eval_res = res.get('eval', {})

    def row(label, f):
        return " & ".join([label] + [f(key, precision, scale) for key, _, precision, scale, _ in COLS[1:-1]]) + r" \\"

    def diff(key, precision, scale):
        val, target = best_val.get(key), eval_res.get(key)
        return f"{(target - val) * scale:+.{precision}f}" if val is not None and target is not None else '---'
    
    headers = ['Dataset'] + [label for _, label, *_ in COLS[1:-1]]
    rows = [row('Best Val', lambda k, p, s: fmt(best_val, k, p, s)),
            row('Target', lambda k, p, s: fmt(eval_res, k, p, s)),
            row('Diff', diff)]

    return latex_table(headers, rows, 'l' + 'r' * (len(COLS) - 2), f'Best val epoch vs. target.')


def write_summary_table(res_dir):
    res = load_res(res_dir)

    sections = [generate_history_table(res), generate_final_table(res)]
    body = '\n\n'.join(s for s in sections if s)

    out_path = os.path.join(res_dir, 'summary_table.tex')
    with open(out_path, 'w') as f:
        f.write(body + '\n')


def main():
    parser = argparse.ArgumentParser(description= "Summary tables from results.json.")
    parser.add_argument('--res_dir', type= str, required= True,
                        help= "Build summary tables from seed*/results.json in this dir.")
    args = parser.parse_args()

    write_summary_table(args.res_dir)




if __name__ == "__main__":
    main()