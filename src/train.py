import argparse
import os, json
import time, math, random, uuid

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import wandb

from dataset import ParcelDataset
from tsvit.TSViTcls import TSViT
from utils import rank_N_contrast


def dann_alpha(p, gamma= 10.0):
    return 2.0 / (1.0 + math.exp(-gamma * p)) - 1.0


parser = argparse.ArgumentParser(description= "TSViT baseline for T3S crop mapping")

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
parser.add_argument('--emb_dropout', type= float, default= 0.0)
parser.add_argument('--pool', type= str, default= 'cls', choices= ['cls', 'mean'])
parser.add_argument('--scale_dim', type= int, default= 4)
parser.add_argument('--adversarial_head', action= 'store_true')
parser.add_argument('--f_dim', type= int, default= 64)
parser.add_argument('--use_pe', action= 'store_true')
parser.add_argument('--use_tpe', action= 'store_true')

# data parameters
parser.add_argument('--num_workers', type= int, default= 4)
parser.add_argument('--cache_dir', type= str, default= 'data/cache')
parser.add_argument('--train_years', type= int, nargs= '+', default= [2019, 2020, 2021, 2022, 2025])
parser.add_argument('--val_years', type= int, nargs= '+', default= [2023])
parser.add_argument('--test_years', type= int, nargs= '+', default= [2024])
parser.add_argument('--acq_type', type= str, default= 'clear', choices= ['clear', 'all'])
parser.add_argument('--bands', type= str, nargs= '+', 
                    default= ['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12'])
parser.add_argument('--temp_var', type= str, default= 'cgdd', choices= ['cgdd', 'cgdd_seasonal'])
parser.add_argument('--min_px', type= int, default= 1)
parser.add_argument('--min_purity', type= float, default= 0.0)
parser.add_argument('--drop_overlay', action= 'store_true')
parser.add_argument('--keep_invalid', action= 'store_true')
parser.add_argument('--min_clear_frac', type= float, default= 0.0)
parser.add_argument('--max_seq_len', type= int, default= 24)
parser.add_argument('--use_temp_subsampling', action= 'store_true')
parser.add_argument('--use_random_subsampling', action= 'store_true')
parser.add_argument('--ignore_background', action= 'store_true',
                    help= "Ignore background class when computing evaluation metrics.")
#parser.add_argument('--use_upsampling', action= 'store_true')
parser.add_argument('--no_normalize_doy', action= 'store_true')
parser.add_argument('--no_normalize_cgdd', action= 'store_true')

# experiment parameters
parser.add_argument('--res_dir', type= str, default= 'storage/')
parser.add_argument('--checkpoint_dir', type= str, default= None)
parser.add_argument('--overwrite', action= 'store_true',
                    help= "Ignore existing checkpoints and start fresh.")
parser.add_argument('--resume', action= 'store_true')
parser.add_argument('--checkpoint_steps', type= int, default= 500)
parser.add_argument('--epochs', type= int, default= 10)
parser.add_argument('--batch_size', type= int, default= 512, 
                    help= "Parcels per GPU.")
parser.add_argument('--debug_steps', type= int, default= None)
parser.add_argument('--accumulate_steps', type= int, default= 1)
parser.add_argument('--grad_clip', type= float, default= 1.0)
parser.add_argument('--pct_start', type= float, default= 0.05)
parser.add_argument('--lr', type= float, default= 1e-3)
parser.add_argument('--lr_start', type= float, default= 1e-4)
parser.add_argument('--lr_end', type= float, default= 1e-7)
parser.add_argument('--weight_decay', type= float, default= 0.05)
parser.add_argument('--val_every', type= int, default= 1)
parser.add_argument('--select_metric', type= str, default= 'mIoU', choices= ['OA', 'mIoU', 'mF1'])
parser.add_argument('--use_class_balance_loss', action= 'store_true')
parser.add_argument('--beta_class_balance', default= 0.9999, type= float)
parser.add_argument('--minibatch_size', type= int, default= 256)
parser.add_argument('--tau', type= float, default= 0.1)
parser.add_argument('--wandb', action= 'store_true')
parser.add_argument('--wandb_project', type= str, default= 'crop-mapping')
parser.add_argument('--wandb_group', type= str, default= None)
parser.add_argument('--wandb_name', type= str, default= None)
parser.add_argument('--wandb_tags', type= str, nargs= '*', default= None)
parser.add_argument('--wandb_mode', type= str, default= 'offline', choices= ['online', 'offline', 'disabled'])

# misc parameters
parser.add_argument('--rdm_seed', type= int, default= 6666)
parser.add_argument('--seed', type= int, default= None)
parser.add_argument('--device', type= str, default= 'cuda')
parser.add_argument('--display_step', type= int, default= 500)
parser.add_argument('--eval_only', action= 'store_true', 
                    help= "Skip training, test res_dir/model.pth")


def build_input(batch, device, use_pe, use_tpe):
    """Builds batched input for TSViT from a dataset batch. Invalid observations are dropped."""
    mask = batch['mask']
    keep = mask.any(dim= 1)
    if not keep.any():
        return None, None, None

    band_vals = batch['band_vals'][keep]
    if use_pe and use_tpe:
        doy = batch['doy'][keep]
        cgdd = batch['cgdd'][keep]
        x = torch.cat([band_vals, doy.unsqueeze(-1), cgdd.unsqueeze(-1)], dim= -1)[:, :, None, None, :]
    elif use_pe:
        doy = batch['doy'][keep]
        x = torch.cat([band_vals, doy.unsqueeze(-1)], dim= -1)[:, :, None, None, :]
    elif use_tpe:
        cgdd = batch['cgdd'][keep]
        x = torch.cat([band_vals, cgdd.unsqueeze(-1)], dim= -1)[:, :, None, None, :]
    else:
        x = band_vals[:, :, None, None, :]
        
    y = batch['label'][keep]
    gdd_anom = batch['gdd_anom'][keep]

    return x.to(device, non_blocking= True), y.to(device, non_blocking= True), gdd_anom.to(device, non_blocking= True)


def compute_metrics(confusion_matrix, ignore_background= False):
    """Confusion matrix (rows = true, cols = predicted) for OA, mIoU, mF1."""
    confusion_matrix = confusion_matrix.copy()
    if ignore_background:
        confusion_matrix[0, :] = 0
    
    tp = np.diag(confusion_matrix)
    fp = confusion_matrix.sum(axis= 0) - tp
    fn = confusion_matrix.sum(axis= 1) - tp
    support = confusion_matrix.sum(axis= 1)

    valid = support > 0
    if not valid.any():
        return {'OA': 0.0, 'mIoU': 0.0, 'mF1': 0.0}
    
    oa = float(tp[valid].sum() / support[valid].sum())
    iou = tp / np.maximum(tp + fp + fn, 1e-8)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-8)
    
    return {'OA': oa, 'mIoU': float(iou[valid].mean()), 'mF1': float(f1[valid].mean())}


# TODO: ignore background label in confusion matrix, save confusion matrix (weight by n_px to compare against paper?)
@torch.no_grad()
def evaluate(model, loader, class_weights, args, device, num_classes):
    model.eval()

    confusion_matrix    = torch.zeros(num_classes**2, dtype= torch.float64, device= device)
    confusion_matrix_px = torch.zeros(num_classes**2, dtype= torch.float64, device= device)
        
    loss, norm = torch.zeros((), device= device), torch.zeros((), device= device)
    for step, batch in enumerate(loader):
        if args.debug_steps and step >= args.debug_steps:
            break
        
        x, y, _ = build_input(batch, device, args.use_pe, args.use_tpe)
        if x is None:
            continue
        n_px = batch['n_px'][batch['mask'].any(dim= 1)].to(device)
        
        logits, _ = model(x)
        loss += F.cross_entropy(logits, y, weight= class_weights, reduction= 'sum')

        norm += class_weights[y].sum() if class_weights is not None else len(y)

        preds = logits.argmax(dim= 1)
        idxs = y * num_classes + preds
        
        confusion_matrix    += torch.bincount(idxs, minlength= num_classes**2)
        confusion_matrix_px += torch.bincount(idxs, weights= n_px, minlength= num_classes**2)

    confusion_matrix, confusion_matrix_px = (m.view(num_classes, num_classes).cpu().numpy() 
                                             for m in (confusion_matrix, confusion_matrix_px))
    
    res = compute_metrics(confusion_matrix, args.ignore_background)
    res.update({f'{k}_px': v for k, v in compute_metrics(confusion_matrix_px, args.ignore_background).items()})
    res.update({'loss': float(loss / norm), 'n': int(confusion_matrix.sum())})

    return res, confusion_matrix, confusion_matrix_px


def format_res(m):
    return (f"loss {m['loss']:.4f} | parcels {m['n']:,} | OA {m['OA']:.2%} mIoU {m['mIoU']:.2%} mF1 {m['mF1']:.2%} | "
              + f"OA_px {m['OA_px']:.2%} mIoU_px {m['mIoU_px']:.2%} mF1_px {m['mF1_px']:.2%}")

    
def iterate(model, optimizer, scheduler, loader, class_weights, args, device, epoch, batches_per_epoch):
    model.train()
    optimizer.zero_grad()
    
    ce_loss, rnc_loss = torch.zeros((), device= device), torch.zeros((), device= device)
    n, t0 = 0, time.time()
    for step, batch in enumerate(loader):
        if step >= batches_per_epoch:
            break

        x, y, gdd_anom = build_input(batch, device, args.use_pe, args.use_tpe)
        if x is not None:
            if args.adversarial_head:
                p = (epoch * batches_per_epoch + step) / (args.epochs * batches_per_epoch)
                model.grl.set_alpha(dann_alpha(p))
            
            logits, f = model(x)

            ce = F.cross_entropy(logits, y, weight= class_weights)
            rnc = rank_N_contrast(f, gdd_anom, args.minibatch_size, args.tau) if args.adversarial_head else torch.zeros_like(ce_loss)
            batch_loss = ce + rnc
            
            (batch_loss / args.accumulate_steps).backward()
            ce_loss += ce.detach()
            rnc_loss += rnc.detach()
            n += 1

        if (step + 1) % args.accumulate_steps == 0 or step + 1 == batches_per_epoch:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if (step + 1) % args.display_step == 0:
            running_ce_loss = float(ce_loss) / max(n, 1)
            running_rnc_loss = float(rnc_loss) / max(n, 1)
            lr = scheduler.get_last_lr()[0]
            throughput = (step + 1) * args.batch_size / (time.time() - t0)
            print(f'  epoch {epoch + 1} step {step + 1}/{batches_per_epoch} | ce loss {running_ce_loss:.4f} | '
                  f'rnc loss {running_rnc_loss:.4f} | lr {lr:.2e} | {throughput:,.0f} parcels/s', flush= True)
            if args.wandb:
                wandb.log({
                    'global_step': epoch * batches_per_epoch + step + 1,
                    'train/ce_loss': running_ce_loss,
                    'train/rnc_loss': running_rnc_loss,
                    'train/lr': lr,
                    'train/throughput': throughput
                })
    
    return float(ce_loss) / max(n, 1)


def main():
    args = parser.parse_args()

    # set seed and device
    seed = args.seed if args.seed is not None else args.rdm_seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    #torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device(args.device)
    
    os.makedirs(args.res_dir, exist_ok= True)
    with open(os.path.join(args.res_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent= 2)
    print(f'train {args.train_years} | val {args.val_years} | test {args.test_years}', flush= True)


    # ------ Weights & Biases ------------------------------------ #

    if args.wandb:
        id_path = os.path.join(args.res_dir, 'wandb_id.txt')
        if args.resume and os.path.exists(id_path):
            run_id = open(id_path).read().strip()
        else:
            run_id = uuid.uuid4().hex[:8]
            with open(id_path, 'w') as f:
                f.write(run_id)

        wandb.init(
            project= args.wandb_project, group= args.wandb_group, name= args.wandb_name,
            tags= args.wandb_tags, mode= args.wandb_mode, id= run_id, 
            resume= 'allow', config= {**vars(args), 'effective_seed': seed}
        )
        wandb.define_metric('global_step')
        wandb.define_metric('train/*', step_metric= 'global_step')
        wandb.define_metric('epoch')
        wandb.define_metric('val/*', step_metric= 'epoch')
        wandb.define_metric('train_epoch/*', step_metric= 'epoch')


    # ------ Data ------------------------------------ #
    
    print("Building datasets...", flush= True)
    dataset_config = dict(
        acq_type= args.acq_type, bands= tuple(args.bands),
        temp_var= args.temp_var,
        min_px= args.min_px, min_purity= args.min_purity,
        drop_overlay= args.drop_overlay, drop_invalid= not args.keep_invalid,
        min_clear_frac= args.min_clear_frac,
        max_seq_len= args.max_seq_len,
        use_temp_subsampling= args.use_temp_subsampling,
        use_random_subsampling= args.use_random_subsampling,
        normalize_doy= not args.no_normalize_doy,
        normalize_cgdd= not args.no_normalize_cgdd
    )
    train_ds = ParcelDataset(args.cache_dir, args.train_years, training= True, **dataset_config)
    norm_stats = dict(band_stats= train_ds.band_stats, doy_stats= train_ds.doy_stats, cgdd_stats= train_ds.cgdd_stats)
    with open(os.path.join(args.res_dir, 'norm_stats.json'), 'w') as f:
        json.dump(norm_stats, f, default= lambda x : x.tolist())
    val_ds  = ParcelDataset(args.cache_dir, args.val_years,  training= False, **norm_stats, **dataset_config)
    test_ds = ParcelDataset(args.cache_dir, args.test_years, training= False, **norm_stats, **dataset_config)
    num_classes = train_ds.num_classes
    print(f'Parcels: train {len(train_ds):,} | val {len(val_ds):,}' + (f' | test {len(test_ds):,}' if test_ds else '')
            + f' | classes {num_classes}', flush= True)

    dataloader_config = dict(
        batch_size= args.batch_size, 
        num_workers= args.num_workers,
        persistent_workers= args.num_workers > 0,
        pin_memory= device.type == 'cuda'
    )
    train_loader = DataLoader(train_ds, shuffle= True,  **dataloader_config)
    val_loader   = DataLoader(val_ds,   shuffle= False, **dataloader_config)
    test_loader  = DataLoader(test_ds,  shuffle= False, **dataloader_config)


    # ------ Model ------------------------------------ #
    
    print("Building model...", flush= True)
    num_time_channels = int(args.use_pe) + int(args.use_tpe)
    model_config = dict(
        img_res= args.img_res, patch_size= args.patch_size, 
        num_classes= num_classes, max_seq_len= args.max_seq_len,
        dim= args.dim, temporal_depth= args.temporal_depth, spatial_depth= args.spatial_depth,
        heads= args.heads, dim_head= args.dim_head,
        dropout= args.dropout, emb_dropout= args.emb_dropout, pool= args.pool,
        scale_dim= args.scale_dim,
        adversarial_head= args.adversarial_head, f_dim= args.f_dim,
        num_channels= len(args.bands) + num_time_channels, num_time_channels= num_time_channels 
    )
    model = TSViT(model_config).to(device)
    print(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}', flush= True)
    
    if args.wandb:
        wandb.config.update({
            'n_params': sum(p.numel() for p in model.parameters()),
            'n_train': len(train_ds),
            'n_val': len(val_ds),
            'num_classes': num_classes
        }, allow_val_change= True)

    class_weights = torch.tensor(train_ds.get_class_weights(args.beta_class_balance), device= device) if args.use_class_balance_loss else None
    optimizer = torch.optim.AdamW(model.parameters(), lr= args.lr, weight_decay= args.weight_decay)
    batches_per_epoch = min(len(train_loader), args.debug_steps) if args.debug_steps else len(train_loader)
    total_steps = args.epochs * math.ceil(batches_per_epoch / args.accumulate_steps)
    warmup_steps = max(1, int(args.pct_start * total_steps))
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor= args.lr_start / args.lr,
                end_factor= 1.0,
                total_iters= warmup_steps,
            ),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max= max(1, total_steps - warmup_steps),
                eta_min= args.lr_end,
            ),
        ],
        milestones= [warmup_steps],
    )

    latest_path, best_path = os.path.join(args.res_dir, 'model_latest.pth'), os.path.join(args.res_dir, 'model_best.pth')
    start_epoch, best, history = 0, -1.0, []
    if args.resume and os.path.exists(latest_path):
        ckpt = torch.load(latest_path, map_location= device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch, best, history = ckpt['epoch'] + 1, ckpt['best'], ckpt['history']
        print(f'resumed from epoch {start_epoch}', flush= True)

    
    # ------ Train ------------------------------------ #
    
    if not args.eval_only:
        for epoch in range(start_epoch, args.epochs):
            t0 = time.time()
            train_loss = iterate(model, optimizer, scheduler, train_loader, class_weights, 
                                 args, device, epoch, batches_per_epoch)
            
            print(f'epoch {epoch + 1}/{args.epochs} | train loss {train_loss:.4f} | {(time.time() - t0) / 60:.1f} min', flush= True)
            if args.wandb:
                wandb.log({
                    'epoch': epoch + 1,
                    'train_epoch/loss': train_loss,
                    'train_epoch/mins': (time.time() - t0) / 60
                })
            
            if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
                val, _, _ = evaluate(model, val_loader, class_weights, args, device, num_classes)
                
                history.append({'epoch': epoch + 1, 'train_loss': train_loss, **val})
                print('  val: ' + format_res(val), flush= True)
                
                if val[args.select_metric] > best:
                    best = val[args.select_metric]
                    torch.save(model.state_dict(), best_path)

                if args.wandb:
                    wandb.log({
                        'epoch': epoch + 1,
                        **{f'val/{k}': v for k, v in val.items()},
                        f'val/best_{args.select_metric}': best
                    })

            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(), 'epoch': epoch, 'best': best, 'history': history}, latest_path)


    # ------ Evaluate best model ------------------------------------ #

    model.load_state_dict(torch.load(best_path, map_location= device))
    res = {'history': history, 'best_' + args.select_metric: best}
    res['val'], val_cm, val_cm_px = evaluate(model, val_loader, class_weights, args, device, num_classes)
    print('best model, val: ' + format_res(res['val']), flush= True)
    np.save(os.path.join(args.res_dir, 'val_confusion_matrix.npy'), val_cm)
    np.save(os.path.join(args.res_dir, 'val_confusion_matrix_px.npy'), val_cm_px)
    if test_loader is not None:
        res['test'], test_cm, test_cm_px = evaluate(model, test_loader, class_weights, args, device, num_classes)
        np.save(os.path.join(args.res_dir, 'test_confusion_matrix.npy'), test_cm)
        np.save(os.path.join(args.res_dir, 'test_confusion_matrix_px.npy'), test_cm_px)
        print('best model, test: ' + format_res(res['test']), flush= True)
    with open(os.path.join(args.res_dir, 'results.json'), 'w') as f:
        json.dump(res, f, indent= 2)

    if args.wandb:
        for split in ('val', 'test'):
            if split in res:
                for k, v in res[split].items():
                    wandb.summary[f'final/{split}/{k}'] = v
        wandb.summary[f'best_val_{args.select_metric}'] = best

        artifact = wandb.Artifact(f'results-{wandb.run.id}', type= 'results')
        for f in os.listdir(args.res_dir):
            if f.endswith(('.npy', '.json')):
                artifact.add_file(os.path.join(args.res_dir, f))
        wandb.log_artifact(artifact)

        wandb.finish()




if __name__ == '__main__':
    main()
