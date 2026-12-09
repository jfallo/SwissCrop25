import statistics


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


def latex_table(headers, rows, align, caption):
    lines = [
        r"\begin{table}[h]",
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