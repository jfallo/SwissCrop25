import os, socket
import math

import torch
import wandb

from utils import per_class_metrics

def dann_alpha(p, gamma= 10.0):
    return 2.0 / (1.0 + math.exp(-gamma * p)) - 1.0

def cycle(loader):
    while True:
        for b in loader:
            yield b

def format_res(m):
    return (f"loss {m['loss']:.4f} | parcels {m['n']:,} | OA {m['OA']:.2%} mIoU {m['mIoU']:.2%} mF1 {m['mF1']:.2%} | "
              + f"OA_px {m['OA_px']:.2%} mIoU_px {m['mIoU_px']:.2%} mF1_px {m['mF1_px']:.2%}")

def load_latest(latest_path, model, optimizer, scheduler, device):
    latest = torch.load(latest_path, map_location= device)

    model.load_state_dict(latest['model'])
    optimizer.load_state_dict(latest['optimizer'])
    scheduler.load_state_dict(latest['scheduler'])

    start_epoch = latest['epoch'] + 1
    history = latest['history']
    best_loss = latest['best_loss']
    best_epoch = latest['best_epoch']
    bad = latest['bad']

    return start_epoch, history, best_loss, best_epoch, bad

def save_best(best_path, model, epoch, best_loss, best_epoch):
    return torch.save({
        'model':      model.state_dict(),
        'epoch':      epoch + 1,
        'best_loss':  best_loss,
        'best_epoch': best_epoch
    }, best_path)

def save_latest(latest_path, model, optimizer, scheduler, epoch, history, best_loss, best_epoch, bad):
    return torch.save({
        'model':      model.state_dict(),
        'optimizer':  optimizer.state_dict(),
        'scheduler':  scheduler.state_dict(),
        'epoch':      epoch,
        'history':    history,
        'best_loss':  best_loss,
        'best_epoch': best_epoch,
        'bad':        bad
    }, latest_path)

def load_final(final_path, model, device):
    final = torch.load(final_path, map_location= device)

    model.load_state_dict(final['model'])

    return final['best_loss'], final['best_epoch']

def init_wandb(args):
    res_dir = os.path.normpath(args.res_dir)
    group = os.path.basename(os.path.dirname(res_dir))
    name  = os.path.basename(res_dir)
    job   = 'eval' if args.eval_only else 'train'

    run = wandb.init(
        project=  args.wandb_project, 
        mode=     args.wandb_mode,
        dir=      args.res_dir,
        group=    group or name,
        name=     f'{group}-{name}' if group else name,
        job_type= job,
        config= {
            **vars(args),
            'host':   socket.gethostname(),
            'job_id': os.environ.get('SLURM_JOB_ID'),
            'gpu':    torch.cuda.get_device_name() if torch.cuda.is_available() else None
        }
    )

    run.define_metric('global_step')
    run.define_metric('*', step_metric= 'global_step')

    return run

def per_class_table(confusion_matrix, ignore_background):
    metrics = per_class_metrics(confusion_matrix, ignore_background)
    cols = ['support', 'precision', 'recall', 'iou', 'f1']
    rows = [[cls, *(float(metrics[col][cls]) for col in cols)] for cls in range(len(confusion_matrix))]
    return wandb.Table(columns= ['class', *cols], data= rows)
