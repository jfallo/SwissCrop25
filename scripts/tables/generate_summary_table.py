import argparse
import glob
import json
import os
import statistics
from collections import defaultdict

# key, label, precision, scale, higher_is_better
COLS = [('train_loss',  'Train Loss',  3,  1,    False),
        ('OA',          'OA',          1,  100,  True),
        ('mIoU',        'mIoU',        1,  100,  True),
        ('mF1',         'mF1',         1,  100,  True),
        ('OA_px',      r'OA$_{w}$',    1,  100,  True),
        ('mIoU_px',    r'mIoU$_{w}$',  1,  100,  True),
        ('mF1_px',     r'mF1$_{w}$',   1,  100,  True),
        ('loss',        'Val Loss',    3,  1,    False)]


def get_stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    mean = statistics.mean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return mean, std


def load_res(res_dir):
    seed_dirs = sorted(glob.glob(os.path.join(res_dir, 'seed*')))
    if not seed_dirs:
        raise FileNotFoundError(f"No seeds found in {res_dir}.")

    results = []
    for seed_dir in seed_dirs:
        res_path = os.path.join(seed_dir, 'results.json')
        if not os.path.exists(res_path):
            raise FileNotFoundError(f"{res_path} not found.")
        with open(res_path) as f:
            results.append(json.load(f))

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

    valid = [row for row in history if row.get('loss') is not None]
    best_row = min(valid, key=lambda row: row['loss']) if valid else None

    return {
        'history': history,
        'eval': eval_res,
        'best_epoch': best_row['epoch'] if best_row else None,
        'best_loss': best_row['loss'] if best_row else None,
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


def latex_table(headers, rows, align, caption):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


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


def generate_comparison_table(res):
    history = res.get('history', [])
    eval_res = res.get('eval', {})
    best_epoch = res.get('best_epoch')
    best_row = next((row for row in history if row.get('epoch') == best_epoch), None)
    if best_row is None:
        return ''

    headers = ['Metric', 'Val', 'Target', 'Diff']
    rows = []
    for key, label, precision, scale, _ in COLS:
        val = best_row.get(key)
        target = eval_res.get(key)
        diff = (f"{(target - val) * scale:+.{precision}f}"
                if val is not None and target is not None else '---'
        )
        rows.append(
            f"{label} & "
            f"{fmt(best_row, key, precision, scale)} & "
            f"{fmt(eval_res, key, precision, scale)} & "
            f"{diff} \\\\"
        )

    return latex_table(headers, rows, 'lrrr', f'Best val epoch vs. target.')


def write_summary_table(res_dir):
    res = load_res(res_dir)

    sections = [generate_history_table(res), generate_comparison_table(res)]
    body = '\n\n'.join(s for s in sections if s)

    out_path = os.path.join(res_dir, 'summary_table.tex')
    with open(out_path, 'w') as f:
        f.write(body + '\n')


def main():
    parser = argparse.ArgumentParser(description= "Summary tables from results.json.")
    parser.add_argument('--res_dir', required= True,
                        help= "Build summary tables from seed*/results.json in this dir.")
    args = parser.parse_args()

    write_summary_table(args.res_dir)




if __name__ == "__main__":
    main()