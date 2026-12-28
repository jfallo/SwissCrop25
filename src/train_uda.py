import argparse
import os, json
import time, math, random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import wandb

from dataset import ParcelDataset
from tsvit.TSViT import TSViT

from utils import rank_N_contrast, compute_metrics
from helpers import dann_alpha, cycle, format_res, save_best, save_latest, load_final, init_wandb, per_class_table




parser = argparse.ArgumentParser(description= "TSViT baseline for T3S and TPE crop mapping")

# model config
parser.add_argument('--img_res', default= 1, type= int,
                    help= "Image size.")
parser.add_argument('--patch_size', default= 1, type=int,
                    help= "Spatial patch size.")
parser.add_argument('--dim', type= int, default= 128)
parser.add_argument('--temporal_depth', type= int, default= 4)
parser.add_argument('--spatial_depth', type= int, default= 0)
parser.add_argument('--heads', type= int, default= 4)
parser.add_argument('--dim_head', type= int, default= 32)
parser.add_argument('--dropout', type= float, default= 0.1)
parser.add_argument('--scale_dim', type= int, default= 4)
parser.add_argument('--adversarial_head', action= 'store_true')
parser.add_argument('--tap_layer', type= int, default= 4)
parser.add_argument('--f_dim', type= int, default= 64)
parser.add_argument('--use_time_pe', action= 'store_true')
parser.add_argument('--use_thermal_pe', action= 'store_true')
parser.add_argument('--pe_scale', type= float, default= 1.0)

# data parameters
parser.add_argument('--num_workers', type= int, default= 4)
parser.add_argument('--cache_dir', type= str, default= 'data/cache')
parser.add_argument('--source_years', type= int, nargs= '+', default= [2019, 2020, 2021, 2022, 2025])
parser.add_argument('--val_year', type= int, default= 2023)
parser.add_argument('--test_year', type= int, default= 2024)
parser.add_argument('--acq_type', type= str, default= 'clear', choices= ['clear', 'all'])
parser.add_argument('--bands', type= str, nargs= '+', 
                    default= ['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12'])
parser.add_argument('--temp_var', type= str, default= 'cgdd', choices= ['TabsD', 'cgdd', 'cgdd_seasonal'])
parser.add_argument('--anom_var', type= str, default= 'gdd',  choices= ['temp',  'gdd',  'gdd_seasonal'])
parser.add_argument('--min_px', type= int, default= 1)
parser.add_argument('--min_purity', type= float, default= 0.9)
parser.add_argument('--drop_overlay', action= 'store_true')
parser.add_argument('--keep_invalid', action= 'store_true')
parser.add_argument('--min_clear_frac', type= float, default= 0.0)
parser.add_argument('--max_seq_len', type= int, default= 24)
parser.add_argument('--use_thermal_subsampling', action= 'store_true')
parser.add_argument('--use_random_subsampling', action= 'store_true')
parser.add_argument('--ignore_background', action= 'store_true',
                    help= "Ignore background class when computing evaluation metrics.")
#parser.add_argument('--use_upsampling', action= 'store_true')
parser.add_argument('--normalize_doy', action= 'store_true')
parser.add_argument('--normalize_cgdd', action= 'store_true')

# experiment parameters
parser.add_argument('--res_dir', type= str, default= 'storage/')
parser.add_argument('--epochs', type= int, default= 15)
parser.add_argument('--batch_size', type= int, default= 512, 
                    help= "Parcels per GPU.")
parser.add_argument('--accumulate_steps', type= int, default= 1)
parser.add_argument('--grad_clip', type= float, default= 1.0)
parser.add_argument('--pct_start', type= float, default= 0.05)
parser.add_argument('--lr', type= float, default= 1e-3)
parser.add_argument('--lr_start', type= float, default= 1e-4)
parser.add_argument('--lr_end', type= float, default= 1e-7)
parser.add_argument('--weight_decay', type= float, default= 0.01)
parser.add_argument('--eval_every', type= int, default= 1)
parser.add_argument('--use_class_balance_loss', action= 'store_true')
parser.add_argument('--beta_class_balance', type= float, default= 0.9999)
parser.add_argument('--select_metric', type= str, default= 'mIoU',
                    choices= ['loss', 'OA', 'mIoU', 'mF1'])
parser.add_argument('--min_delta', type= float, default= 0.0)
parser.add_argument('--patience', type= int, default= 5)
parser.add_argument('--n_tokens', type= int, default= 8)
parser.add_argument('--minibatch_size', type= int, default= 512)
parser.add_argument('--tau', type= float, default= 0.1)

# misc parameters
parser.add_argument('--rdm_seed', type= int, default= 6666)
parser.add_argument('--seed', type= int, default= None)
parser.add_argument('--device', type= str, default= 'cuda')
parser.add_argument('--display_steps', type= int, default= 500)
parser.add_argument('--save_res', action= 'store_true')
parser.add_argument('--eval_only', action= 'store_true', 
                    help= "Skip training.")

# logging
parser.add_argument('--wandb_mode', type= str, default= 'disabled', choices= ['disabled', 'online', 'offline'])
parser.add_argument('--wandb_project', type= str, default= 'SwissCrop25')
parser.add_argument('--log_steps', type= int, default= 50,
                    help= "Training steps between wandb logs.")


def build_input(batch, device, use_time_pe, use_thermal_pe):
    """Builds batched input for TSViT from a dataset batch. Invalid observations are dropped."""
    mask = batch['mask']
    keep = mask.any(dim= 1)
    if not keep.any():
        return None, None, None, None

    band_vals = batch['band_vals'][keep]
    if use_time_pe and use_thermal_pe:
        doy = batch['doy'][keep]
        cgdd = batch['cgdd'][keep]
        x = torch.cat([band_vals, doy.unsqueeze(-1), cgdd.unsqueeze(-1)], dim= -1)[:, :, None, None, :]
    elif use_time_pe:
        doy = batch['doy'][keep]
        x = torch.cat([band_vals, doy.unsqueeze(-1)], dim= -1)[:, :, None, None, :]
    elif use_thermal_pe:
        cgdd = batch['cgdd'][keep]
        x = torch.cat([band_vals, cgdd.unsqueeze(-1)], dim= -1)[:, :, None, None, :]
    else:
        x = band_vals[:, :, None, None, :]
        
    y = batch['label'][keep]
    anom = batch['anom'][keep]
    padding = ~mask[keep]

    return x.to(device), y.to(device), anom.to(device), padding.to(device)


@torch.no_grad()
def evaluate(model, loader, class_weights, args, device, n_classes, save_path= None):
    model.eval()

    confusion_matrix    = torch.zeros(n_classes**2, dtype= torch.float64, device= device)
    confusion_matrix_px = torch.zeros(n_classes**2, dtype= torch.float64, device= device)

    out = defaultdict(list)
    
    loss, denom = torch.zeros((), device= device), torch.zeros((), device= device)
    for batch in loader:
        x, y, _, padding = build_input(batch, device, args.use_time_pe, args.use_thermal_pe)
        if x is None:
            continue
        n_px = batch['n_px'][batch['mask'].any(dim= 1)].to(device)
        
        logits, _ = model(x, padding)
        loss += F.cross_entropy(logits, y, weight= class_weights, reduction= 'sum')

        denom += class_weights[y].sum() if class_weights is not None else len(y)

        preds = logits.argmax(dim= 1)
        idxs = y * n_classes + preds
        
        confusion_matrix    += torch.bincount(idxs, minlength= n_classes**2)
        confusion_matrix_px += torch.bincount(idxs, weights= n_px, minlength= n_classes**2)

        if save_path is not None:
            keep = batch['mask'].any(dim= 1)
            out['parcel_id'].append(np.array(batch['parcel_id'])[keep.numpy()])
            out['y'].append(y.cpu().numpy())
            out['pred'].append(preds.cpu().numpy())
            for name, anom in batch['anoms'].items():
                out[f'{name}_anom'].append(anom[keep].cpu().numpy())

    if save_path is not None:
        np.savez(save_path, **{key: np.concatenate(val) for key, val in out.items()})

    confusion_matrix, confusion_matrix_px = (m.view(n_classes, n_classes).cpu().numpy() 
                                             for m in (confusion_matrix, confusion_matrix_px))
    res = compute_metrics(confusion_matrix, args.ignore_background)
    res.update({f'{k}_px': v for k, v in compute_metrics(confusion_matrix_px, args.ignore_background).items()})
    res.update({'loss': float(loss / denom), 'n': int(confusion_matrix.sum())})

    return res, confusion_matrix, confusion_matrix_px


def iterate(model, optimizer, scheduler, loader, target_iter, class_weights, args, device, epoch, batches_per_epoch, n_classes):
    model.train()
    optimizer.zero_grad()

    ce_loss  = torch.zeros((), device= device)
    rnc_loss = torch.zeros((), device= device)
    alpha, grad_norm = None, None
    
    log_ce  = torch.zeros((), device= device)
    log_rnc = torch.zeros((), device= device)
    log_n   = 0
    wait_time, start_time = 0.0, time.time()

    load_time = time.time()
    for step, batch in enumerate(loader):
        wait_time += time.time() - load_time

        if args.adversarial_head:
            p = (epoch * batches_per_epoch + step) / (args.epochs * batches_per_epoch)
            alpha = dann_alpha(p)
            model.grl.set_alpha(alpha)

        x_s, y_s, anom_s, padding_s = build_input(batch, device, args.use_time_pe, args.use_thermal_pe)
        if x_s is not None:
            logits, f_s = model(x_s, padding_s)
            ce = F.cross_entropy(logits, y_s, weight= class_weights)
            
            rnc = torch.zeros_like(ce) 
            if args.adversarial_head:
                load_time = time.time()
                batch_t = next(target_iter)
                wait_time += time.time() - load_time
                
                x_t, _, anom_t, padding_t = build_input(batch_t, device, args.use_time_pe, args.use_thermal_pe)
                if x_t is not None:
                    _, f_t = model(x_t, padding_t)
                    f, anom = torch.cat([f_s, f_t]), torch.cat([anom_s, anom_t])

                    tokens = torch.randperm(n_classes, device= device)[:args.n_tokens]
                    rnc = torch.stack([rank_N_contrast(f[:, k], anom, args.minibatch_size, args.tau)
                                       for k in tokens]).mean()
                        
            loss = (ce + rnc) / args.accumulate_steps
            loss.backward()

            ce_loss  += ce.detach()
            rnc_loss += rnc.detach()

            log_ce  += ce.detach()
            log_rnc += rnc.detach()
            log_n   += 1

        if (step + 1) % args.accumulate_steps == 0 or (step + 1) == batches_per_epoch:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if (step + 1) % args.display_steps == 0:
            running_ce_loss  = float(ce_loss)  / (step + 1)
            running_rnc_loss = float(rnc_loss) / (step + 1)
            print(f'  epoch {epoch + 1} step {step + 1}/{batches_per_epoch} | ce loss {running_ce_loss:.4f} | rnc loss {running_rnc_loss:.4f}', flush= True)

        if (step + 1) % args.log_steps == 0 or (step + 1) == batches_per_epoch:
            elapsed_time = time.time() - start_time
            log = {'global_step':       epoch * batches_per_epoch + step + 1,
                   'epoch':             epoch + (step + 1) / batches_per_epoch,
                   'train/lr':          optimizer.param_groups[0]['lr'],
                   'perf/wait_pct':     wait_time / max(elapsed_time, 1e-8),
                   'perf/sec_per_step': elapsed_time / ((step % args.log_steps) + 1)}
            if log_n:
                log['train/ce_loss'] = float(log_ce) / log_n
                if args.adversarial_head:
                    log['train/rnc_loss'] = float(log_rnc) / log_n
            if grad_norm is not None:
                log['train/grad_norm'] = float(grad_norm)
            if alpha is not None:
                log['train/alpha'] = alpha
            wandb.log(log)

            log_ce.zero_()
            log_rnc.zero_()
            log_n = 0
            wait_time, start_time = 0.0, time.time()
        load_time = time.time()
    
    return float(ce_loss) / (step + 1)


def main():
    args = parser.parse_args()
    device = torch.device(args.device)
    seed = args.seed if args.seed is not None else args.rdm_seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sign = 1.0 if args.select_metric == 'loss' else -1.0
    
    os.makedirs(args.res_dir, exist_ok= True)
    with open(os.path.join(args.res_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent= 2)
    print(f'source {args.source_years} | target {[args.val_year, args.test_year]} | val {args.val_year} | test {args.test_year}', flush= True)


    # ------ Data ------------------------------------ #
    
    dataset_config = dict(acq_type= args.acq_type,
                          bands= tuple(args.bands),
                          temp_var= args.temp_var,
                          anom_var= args.anom_var,
                          min_px= args.min_px,
                          drop_overlay= args.drop_overlay,
                          drop_invalid= not args.keep_invalid,
                          max_seq_len= args.max_seq_len,
                          use_thermal_subsampling= args.use_thermal_subsampling,
                          use_random_subsampling= args.use_random_subsampling,
                          normalize_doy= args.normalize_doy,
                          normalize_cgdd= args.normalize_cgdd)
    source_ds = ParcelDataset(args.cache_dir, args.source_years, training= True, 
                              min_purity= args.min_purity, min_clear_frac= args.min_clear_frac, **dataset_config)
    norm_stats = dict(band_stats= source_ds.band_stats, doy_stats= source_ds.doy_stats, cgdd_stats= source_ds.cgdd_stats)
    with open(os.path.join(args.res_dir, 'norm_stats.json'), 'w') as f:
        json.dump(norm_stats, f, default= lambda x: x.tolist())
    target_ds = ParcelDataset(args.cache_dir, [args.val_year, args.test_year], training= True,  **norm_stats, 
                              min_purity= args.min_purity, min_clear_frac= args.min_clear_frac, **dataset_config)
    val_ds    = ParcelDataset(args.cache_dir, args.val_year,  training= False, **norm_stats, 
                              min_purity= 0.0, min_clear_frac= 0.0, **dataset_config)
    test_ds   = ParcelDataset(args.cache_dir, args.test_year, training= False, **norm_stats, 
                              min_purity= 0.0, min_clear_frac= 0.0, **dataset_config)

    loader_config = dict(batch_size= args.batch_size, 
                         num_workers= args.num_workers, 
                         persistent_workers= args.num_workers > 0,
                         pin_memory= device.type == 'cuda')
    source_loader = DataLoader(source_ds, shuffle= True,  **loader_config)
    target_loader = DataLoader(target_ds, shuffle= True,  **loader_config)
    val_loader    = DataLoader(val_ds,    shuffle= False, **loader_config)
    test_loader   = DataLoader(test_ds,   shuffle= False, **loader_config)

    target_iter = cycle(target_loader)
    
    n_classes = source_ds.n_classes


    # ------ Weights & Biases ------------------------------------ #

    run = init_wandb(args)
    run.config.update({'n_source':  len(source_ds),
                       'n_target':  len(target_ds),
                       'n_val':     len(val_ds),
                       'n_test':    len(test_ds),
                       'n_classes': n_classes,
                       'batches_per_epoch': len(source_loader)})


    # ------ Model ------------------------------------ #
    
    n_temporal_channels = int(args.use_time_pe) + int(args.use_thermal_pe)
    model_config = dict(img_res= args.img_res, patch_size= args.patch_size,
                        n_channels= len(args.bands), n_temporal_channels= n_temporal_channels,
                        n_classes= n_classes, n_frames= args.max_seq_len,
                        dim= args.dim, temporal_depth= args.temporal_depth, spatial_depth= args.spatial_depth,
                        heads= args.heads, dim_head= args.dim_head,
                        dropout= args.dropout, scale_dim= args.scale_dim,
                        pe_scale= args.pe_scale,
                        adversarial_head= args.adversarial_head, tap_layer= args.tap_layer, f_dim= args.f_dim)
    model = TSViT(model_config).to(device)
    
    class_weights = torch.tensor(source_ds.get_class_weights(args.beta_class_balance), device= device, dtype= torch.float32) if args.use_class_balance_loss else None
    optimizer = torch.optim.AdamW(model.parameters(), lr= args.lr, weight_decay= args.weight_decay)
    batches_per_epoch = len(source_loader)
    total_steps = args.epochs * math.ceil(batches_per_epoch / args.accumulate_steps)
    warmup_steps = max(1, int(args.pct_start * total_steps))
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers= [
            torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor= args.lr_start / args.lr, end_factor= 1.0,
                total_iters= warmup_steps
            ),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max= max(1, total_steps - warmup_steps),
                eta_min= args.lr_end
            ),
        ],
        milestones= [warmup_steps]
    )

    
    # ------ Train ------------------------------------ #

    latest_path = os.path.join(args.res_dir, 'model_latest.pth')
    best_path   = os.path.join(args.res_dir, 'model_best.pth')
    if not args.eval_only and os.path.exists(best_path):
        os.remove(best_path)
    best_score, best_eval, best_epoch, n_bad = float('inf'), None, None, 0

    history = []
    if not args.eval_only:
        early_stop = False
        for epoch in range(args.epochs):
            if early_stop:
                break
            
            t0 = time.time()
            train_loss = iterate(model, optimizer, scheduler, source_loader, target_iter, class_weights, 
                                 args, device, epoch, batches_per_epoch, n_classes)
            run_time = (time.time() - t0) / 60
            print(f'epoch {epoch + 1}/{args.epochs} | train loss {train_loss:.4f} | {run_time:.1f} mins', flush= True)
            
            if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
                eval, _, _ = evaluate(model, val_loader, class_weights, args, device, n_classes)
                history.append({'epoch': epoch + 1, 'train_loss': train_loss, **eval})
                print('  eval: ' + format_res(eval), flush= True)

                score = sign * eval[args.select_metric]
                if score < best_score - args.min_delta:
                    best_score, best_eval, best_epoch, n_bad = score, eval[args.select_metric], epoch + 1, 0
                    save_best(best_path, model, epoch, args.select_metric, best_eval, best_epoch)
                else:
                    n_bad += 1
                    if n_bad >= args.patience:
                        print(f"Early stopping: no improvement for {n_bad} epoch evals (best epoch {best_epoch}, best {args.select_metric} {best_eval:.4f}).", flush= True)
                        early_stop = True

                wandb.log({'global_step':    (epoch + 1) * batches_per_epoch, 
                           'epoch':           epoch + 1,
                           'perf/epoch_mins': run_time,
                           **{f'val/{key}': val for key, val in eval.items()}})
            
            save_latest(latest_path, model, optimizer, scheduler, epoch, history, args.select_metric, best_eval, best_epoch, n_bad)


    # ------ Evaluate final model ------------------------------------ #

    final_path = best_path if os.path.exists(best_path) else latest_path
    _, best_eval, best_epoch = load_final(final_path, model, device)

    if args.save_res:
        evaluate(model, val_loader, class_weights, args, device, n_classes, save_path= os.path.join(args.res_dir, 'val_res.npz'))
    save_path = os.path.join(args.res_dir, 'test_res.npz') if args.save_res else None
    
    res = {'history': history, 'best_epoch': best_epoch, 'best_eval': best_eval}
    res['eval'], confusion_matrix, confusion_matrix_px = evaluate(model, test_loader, class_weights, args, device, n_classes, save_path)
    np.save(os.path.join(args.res_dir, 'confusion_matrix.npy'),    confusion_matrix)
    np.save(os.path.join(args.res_dir, 'confusion_matrix_px.npy'), confusion_matrix_px)
    print('final model, target: ' + format_res(res['eval']), flush= True)
    with open(os.path.join(args.res_dir, 'results.json'), 'w') as f:
        json.dump(res, f, indent= 2)

    run.summary.update({'best_epoch': best_epoch, 'best_eval': best_eval,
                        **{f'test/{key}': val for key, val in res['eval'].items()}})
    if args.wandb_mode != 'disabled':
        run.summary['test/per_class']    = per_class_table(confusion_matrix, args.ignore_background)
        run.summary['test/per_class_px'] = per_class_table(confusion_matrix_px, args.ignore_background)
    run.finish()




if __name__ == '__main__':
    main()
