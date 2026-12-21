# src/predict_test.py
import argparse, json, os
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import ParcelDataset
from src.tsvit.TSViT import TSViT
from src.helpers import load_final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--res_dir', required= True)
    parser.add_argument('--device', default= 'cpu')
    parser.add_argument('--num_workers', type= int, default= 4)
    args = parser.parse_args()
    device = torch.device(args.device)

    train_args = json.load(open(os.path.join(args.res_dir, 'args.json')))

    norm_stats = json.load(open(os.path.join(args.res_dir, 'norm_stats.json')))
    ds_config = dict(acq_type= train_args['acq_type'], 
                     bands= tuple(train_args['bands']), 
                     temp_var= train_args['temp_var'],
                     min_px= train_args['min_px'], 
                     drop_overlay= train_args['drop_overlay'], 
                     drop_invalid= not train_args['keep_invalid'],
                     max_seq_len= train_args['max_seq_len'], 
                     use_thermal_subsampling= train_args['use_thermal_subsampling'],
                     use_random_subsampling= train_args['use_random_subsampling'],
                     normalize_doy= train_args['normalize_doy'], 
                     normalize_cgdd= train_args['normalize_cgdd'],
                     min_purity= 0.0, min_clear_frac= 0.0)
    val_ds  = ParcelDataset(train_args['cache_dir'], train_args['val_year'], training= False, 
                            **norm_stats, **ds_config)
    test_ds = ParcelDataset(train_args['cache_dir'], train_args['test_year'], training= False, 
                            **norm_stats, **ds_config)
    val_loader  = DataLoader(val_ds, batch_size= train_args['batch_size'], shuffle= False, num_workers= args.num_workers)
    test_loader = DataLoader(test_ds, batch_size= train_args['batch_size'], shuffle= False, num_workers= args.num_workers)

    n_temporal_channles = int(train_args['use_time_pe']) + int(train_args['use_thermal_pe'])
    model = TSViT(dict(img_res= train_args['img_res'], 
                       patch_size= train_args['patch_size'], 
                       n_channels= len(train_args['bands']),
                       n_temporal_channels= n_temporal_channles, 
                       n_classes= test_ds.n_classes, 
                       n_frames= train_args['max_seq_len'],
                       dim= train_args['dim'], 
                       temporal_depth= train_args['temporal_depth'], 
                       spatial_depth= train_args['spatial_depth'],
                       heads= train_args['heads'], 
                       dim_head= train_args['dim_head'], 
                       dropout= train_args['dropout'], 
                       scale_dim= train_args['scale_dim'],
                       pe_scale= train_args.get('pe_scale', 1.0), 
                       adversarial_head= train_args.get('adversarial_head', False),
                       tap_layer= train_args.get('tap_layer', train_args['temporal_depth']), 
                       f_dim= train_args.get('f_dim', 64))).to(device)
    best, latest = (os.path.join(args.res_dir, f) for f in ('model_best.pth', 'model_latest.pth'))
    load_final(best if os.path.exists(best) else latest, model, device)
    model.eval()


    res = {key: [] for key in ('y', 'pred', 'gdd_anom')}
    with torch.no_grad():
        for batch in val_loader:
            keep = batch['mask'].any(dim= 1)
            if not keep.any():
                continue

            x = [batch['band_vals'][keep]]
            if train_args['use_time_pe']:
                x.append(batch['doy'][keep].unsqueeze(-1))
            if train_args['use_thermal_pe']:
                x.append(batch['cgdd'][keep].unsqueeze(-1))
            x = torch.cat(x, -1)[:, :, None, None, :].to(device)
            
            logits, _ = model(x, (~batch['mask'][keep]).to(device))
            res['pred'].append(logits.argmax(1).cpu().numpy())
            res['y'].append(batch['label'][keep].numpy())
            res['gdd_anom'].append(batch['gdd_anom'][keep].numpy())
    np.savez(os.path.join(args.res_dir, 'val_res.npz'), **{key: np.concatenate(val) for key, val in res.items()})


    res = {key: [] for key in ('y', 'pred', 'gdd_anom')}
    with torch.no_grad():
        for batch in test_loader:
            keep = batch['mask'].any(dim= 1)
            if not keep.any():
                continue

            x = [batch['band_vals'][keep]]
            if train_args['use_time_pe']:
                x.append(batch['doy'][keep].unsqueeze(-1))
            if train_args['use_thermal_pe']:
                x.append(batch['cgdd'][keep].unsqueeze(-1))
            x = torch.cat(x, -1)[:, :, None, None, :].to(device)
            
            logits, _ = model(x, (~batch['mask'][keep]).to(device))
            res['pred'].append(logits.argmax(1).cpu().numpy())
            res['y'].append(batch['label'][keep].numpy())
            res['gdd_anom'].append(batch['gdd_anom'][keep].numpy())
    np.savez(os.path.join(args.res_dir, 'test_res.npz'), **{key: np.concatenate(val) for key, val in res.items()})




if __name__ == "__main__":
    main()
