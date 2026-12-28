import numpy as np
import torch
from torch.nn import functional as F


def rank_N_contrast(f, g, batch_size, tau):
    N = f.shape[0]
    if N < 3:
        return f.sum() * 0.0
    if N > batch_size:
        sel = torch.randperm(N, device= f.device)[:batch_size]
        f, g, N = f[sel], g[sel], batch_size

    f = F.normalize(f, dim= 1)
    logits = f @ f.T / tau

    g = g.reshape(N, -1).float()
    dists = torch.cdist(g, g, p= 1)
    dists = dists.masked_fill(torch.eye(N, dtype= torch.bool, device= f.device), -1.0)
    dists_sorted, order = dists.sort(dim= 1)
    logits_sorted = logits.gather(1, order)

    # log of the suffix sum, stable at small tau
    log_suffix = logits_sorted.flip(1).logcumsumexp(1).flip(1)
    log_denom = log_suffix.gather(1, torch.searchsorted(dists_sorted, dists_sorted))

    log_prob = logits_sorted - log_denom
    valid = dists_sorted >= 0
    loss = -(log_prob * valid).sum(1) / valid.sum(1)
    
    return loss.mean()


def per_class_metrics(confusion_matrix, ignore_background= False):
    cm = confusion_matrix.copy()
    if ignore_background:
        cm[0, :] = 0

    tp = np.diag(cm)
    support, pred = cm.sum(axis= 1), cm.sum(axis= 0)
    union = support + pred - tp

    return {'support':   support,
            'precision': tp / np.maximum(pred, 1e-8),
            'recall':    tp / np.maximum(support, 1e-8),
            'iou':       tp / np.maximum(union, 1e-8),
            'f1':        2*tp / np.maximum(support + pred, 1e-8)}


def compute_metrics(confusion_matrix, ignore_background= False):
    metrics = per_class_metrics(confusion_matrix, ignore_background)
    support = metrics['support']
    
    valid = support > 0
    if not valid.any():
        return {'OA': 0.0, 'mIoU': 0.0, 'mF1': 0.0}

    oa  = float((metrics['recall'] * support)[valid].sum() / support[valid].sum())
    iou = metrics['iou']
    f1  = metrics['f1']

    return {'OA': oa, 'mIoU': float(iou[valid].mean()), 'mF1': float(f1[valid].mean())}
