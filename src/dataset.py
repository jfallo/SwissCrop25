import os
import json

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset


class ParcelDataset(Dataset):
    def __init__(
        self,
        cache_dir, years, 
        acq_type= 'clear', bands= ('B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12'), 
        temp_var= 'cgdd', anom_var= 'gdd',
        doy_stats= None, cgdd_stats= None, band_stats= None,
        min_px= 1, min_purity= 0.0, drop_overlay= False, drop_invalid= True,
        min_clear_frac= 0.0,
        max_seq_len= 24,
        use_thermal_subsampling= False,
        use_random_subsampling= False,
        normalize_doy= False, normalize_cgdd= False,
        training= False
    ):
        self.cache_dir            = cache_dir
        self.years                = self._ensure_list(years)
        self.acq_type             = acq_type
        self.bands                = bands
        self.temp_var             = temp_var
        self.anom_var             = anom_var
        self.doy_stats            = doy_stats
        self.cgdd_stats           = cgdd_stats
        self.band_stats           = band_stats
        self.normalize_doy        = normalize_doy
        self.normalize_cgdd       = normalize_cgdd
        # parcel filters
        self.min_px               = min_px
        self.min_purity           = min_purity
        self.drop_overlay         = drop_overlay
        self.drop_invalid         = drop_invalid
        # observation filters
        self.min_clear_frac       = min_clear_frac
        # time dimension setup
        self.max_seq_len          = max_seq_len
        # sampling methods
        self.use_thermal_subsampling = use_thermal_subsampling
        self.use_random_subsampling  = use_random_subsampling
        # misc
        self.training             = training
        self._handles             = {}  # references to open memory-mapped arrays


        # load metadata from cache dir
        with open(os.path.join(cache_dir, 'meta.json')) as f:
            meta = json.load(f)

        # availability check
        for y in self.years:
            assert y in meta['years'], f"Year {y} not in cached data."
        assert acq_type in meta['acq_types'], f"Acquisition type {acq_type} not in cached data."
        for band in bands:
            assert band in meta['bands'], f"Band {band} not in cached data."
        assert temp_var in ('cgdd', 'cgdd_seasonal'), f"Temperature variable {self.temp_var} not in cached data."
        if normalize_doy and doy_stats is None and not training:
            raise ValueError("normalize_doy=True requires doy_stats (compute them on the training dataset).")
        if normalize_cgdd and cgdd_stats is None and not training:
            raise ValueError("normalize_cgdd=True requires cgdd_stats (compute them on the training dataset).")

        self.n_classes = meta['labels']['n_classes']
        # band positions in band value arrays
        self.band_locs = np.array([meta['bands'].index(band) for band in bands])
        # temperature variable positions in cell climate data array
        self.cgdd_loc = meta['cl_data'].index('cgdd')
        self.temp_var_loc = meta['cl_data'].index(self.temp_var)
        
        # global indexing by (year, parcel)
        g_y = []
        g_p = []
        # load yearly data from cache dir
        self.y_data = []
        for i, y in enumerate(self.years):
            y_dir = os.path.join(self.cache_dir, str(y))
            with open(os.path.join(y_dir, 'meta.json')) as f:
                y_meta = json.load(f)
            assert y_meta['year'] == y, "Year mismatch."

            # load parcels
            p = pd.read_parquet(os.path.join(y_dir, 'parcels.parquet'), columns= meta['p_data'])
            p_obs_starts = np.load(os.path.join(y_dir, 'observations/parcel_starts.npy'))

            # filter parcels
            keep = (p['n_px'] >= min_px) & (p['mean_purity'].fillna(0.0) >= min_purity)
            if drop_overlay:
                keep &= ~p['overlay_flag'].astype(bool)
            rows = np.flatnonzero(keep.to_numpy())
            if drop_invalid:
                rows = rows[self._count_valid_obs(y_dir, rows, p['n_px'].to_numpy(dtype= np.int64), p_obs_starts) > 0]

            # get parcel-level data
            p = p.iloc[rows]
            p_ids = p['parcel_id'].to_numpy()
            p_n_pxs = p['n_px'].to_numpy(dtype= np.int64)
            p_cell_idxs = p['cell_idx'].to_numpy(dtype= np.int64)
            p_labels = p['label'].to_numpy(dtype= np.int64)
            p_anoms = {}
            for name in ('temp', 'gdd', 'gdd_seasonal'):
                anom_path = os.path.join(y_dir, f'{name}_anom.npy')
                assert os.path.exists(anom_path), f"{name} anomaly not in cached data."
                anom = np.load(anom_path, mmap_mode= 'r')
                anom = anom if 'seasonal' in name else anom.mean(axis= 1)
                p_anoms[name] = np.asarray(anom, dtype= np.float32)[p_cell_idxs]

            # store year
            self.y_data.append({
                'dir': y_dir,
                'meta': y_meta,
                'p': {
                    'rows': rows,
                    'ids': p_ids,
                    'n_pxs': p_n_pxs,
                    'cell_idxs': p_cell_idxs,
                    'labels': p_labels,
                    'obs_starts': p_obs_starts,
                    'anoms': p_anoms
                }
            })

            g_y.append(np.full(len(rows), i, dtype= np.int32))
            g_p.append(np.arange(len(rows), dtype= np.int64))
        
        self._g_y = np.concatenate(g_y)
        self._g_p = np.concatenate(g_p)

        
        if training:
            # compute normalization statistics
            if normalize_doy and doy_stats is None:
                self.doy_stats = self.compute_time_stats('doy')
            if normalize_cgdd and cgdd_stats is None:
                self.cgdd_stats = self.compute_time_stats('cgdd')
            if band_stats is None:
                self.band_stats = self.compute_band_stats()




    @staticmethod
    def _ensure_list(x):
        return x if isinstance(x, (list, tuple)) else [x]


    def _check_obs_valid(self, clear_frac, n_clear_px):
        """Check observations meet the minimum required number and fraction of clear pixels."""
        valid = clear_frac >= self.min_clear_frac
        if self.acq_type == 'clear':
            valid &= n_clear_px > 0
        return valid

    def _count_valid_obs(self, y_dir, rows, n_px, p_obs_starts, chunk_size= 50_000):
        """Number of usable observations per kept parcel (clear pixels, minimum clear fraction)."""
        y_obs_dir = os.path.join(y_dir, 'observations')
        n_clear_px = np.load(os.path.join(y_obs_dir, 'n_clear_px.npy'), mmap_mode= 'r')
 
        counts = np.zeros(len(rows), dtype= np.int64)
        for a in range(0, len(rows), chunk_size):
            r = rows[a:a + chunk_size]
            r_lo, r_hi = int(r[0]), int(r[-1])
            lo, hi = int(p_obs_starts[r_lo]), int(p_obs_starts[r_hi + 1])
 
            chunk_n_px = np.repeat(n_px[r_lo:r_hi + 1], np.diff(p_obs_starts[r_lo:r_hi + 2]))
            chunk_n_clear_px = np.asarray(n_clear_px[lo:hi])
            chunk_clear_frac = chunk_n_clear_px / np.maximum(chunk_n_px, 1)
            
            valid = self._check_obs_valid(chunk_clear_frac, chunk_n_clear_px)
            n_valid = np.concatenate(([0], np.cumsum(valid)))
            
            counts[a:a + chunk_size] = n_valid[p_obs_starts[r+1] - lo] - n_valid[p_obs_starts[r] - lo]
 
        return counts


    def __len__(self):
        return len(self._g_p)

    def __getstate__(self):
        state = self.__dict__.copy()
        # workers load only memory-mapped arrays relevant to themselves
        state['_handles'] = {}
        return state

    def _open(self, i):
        h = self._handles.get(i)
        if h is None:
            y_dir = self.y_data[i]['dir']
            y_obs_dir = os.path.join(y_dir, 'observations')
            
            h = {
                'd_idx': np.load(os.path.join(y_obs_dir, 'd_idx.npy'), mmap_mode= 'r'),
                'n_clear_px': np.load(os.path.join(y_obs_dir, 'n_clear_px.npy'), mmap_mode= 'r'),
                'band_vals': np.load(os.path.join(y_obs_dir, f's2_bands_{self.acq_type}.npy'), mmap_mode= 'r'),
                'cl_table': np.load(os.path.join(y_dir, 'cl_table.npy'), mmap_mode= 'r')
            }
            
            self._handles[i] = h

        return h


    def _sliding_window(self, idx, clear_frac):
        """Clearest valid observations per K time segments of equal number of observations."""
        K = self.max_seq_len
        segments = np.array_split(idx, min(K, len(idx)))
        obs = np.array([segment[np.argmax(clear_frac[segment])] for segment in segments], dtype= np.int64)
        return obs

    def _T3S(self, idx, cgdd, clear_frac):
        """K equal-width bins over the parcel's own CGDD range, choosing the clearest observation per bin."""
        K = self.max_seq_len
        finite = cgdd[np.isfinite(cgdd)]
        lo, hi = finite.min(), finite.max()
        if hi > lo:
            bins = np.minimum(((cgdd[idx] - lo) / (hi - lo) * K).astype(np.int64), K - 1)
        else:
            bins = np.zeros(len(idx), dtype= np.int64)
        by_clear_frac = np.lexsort((-clear_frac[idx], bins))
        _, first = np.unique(bins[by_clear_frac], return_index= True)
        obs = idx[by_clear_frac[first]]
        return obs

    def _get_obs(self, valid, cgdd, clear_frac):
        valid = np.flatnonzero(valid)
        if len(valid) == 0:
            return valid, valid
        elif len(valid) <= self.max_seq_len:
            return valid, np.arange(len(valid), dtype= np.int64)

        if self.use_thermal_subsampling:
            obs = self._T3S(valid, cgdd, clear_frac)
        elif self.use_random_subsampling and self.training:
            obs = np.sort(np.random.choice(valid, self.max_seq_len, replace= False))
        else:
            obs = self._sliding_window(valid, clear_frac)
        
        loc = np.arange(len(obs), dtype= np.int64)

        return obs, loc

    def __getitem__(self, j):
        y_idx = int(self._g_y[j])
        p_idx = int(self._g_p[j])

        year = self.years[y_idx]
        last_winter_day = (pd.Timestamp(f'{year}-03-01') - pd.Timestamp(f'{year-1}-09-01')).days - 1

        y_parcels = self.y_data[y_idx]['p']
        data = self._open(y_idx)

        row = y_parcels['rows'][p_idx]
        start, end = y_parcels['obs_starts'][row], y_parcels['obs_starts'][row + 1]

        d_idx      = data['d_idx'][start:end]
        cell_idx   = y_parcels['cell_idxs'][p_idx]
        n_px       = y_parcels['n_pxs'][p_idx]
        n_clear_px = data['n_clear_px'][start:end]
        clear_frac = n_clear_px / np.maximum(n_px, 1)
        doy        = d_idx
        cgdd       = data['cl_table'][cell_idx, d_idx, self.cgdd_loc] - data['cl_table'][cell_idx, last_winter_day, self.cgdd_loc]
        if self.temp_var == 'cgdd_seasonal':
            cgdd_seasonal = data['cl_table'][cell_idx, d_idx, self.temp_var_loc]
        band_vals  = data['band_vals'][start:end][:, self.band_locs]
        
        # filter observations
        valid = self._check_obs_valid(clear_frac, n_clear_px)
        valid &= ~np.isnan(band_vals).any(axis= 1)
        valid &= ~np.isnan(cgdd)
        if self.temp_var == 'cgdd_seasonal':
            valid &= ~np.isnan(cgdd_seasonal)

        # get observations
        obs, loc = self._get_obs(valid, cgdd, clear_frac)

        obs_doy = doy[obs].astype(np.float32)
        if self.normalize_doy and self.doy_stats is not None:
            obs_doy = (obs_doy - self.doy_stats['mean']) / self.doy_stats['std']
        obs_cgdd = cgdd[obs].astype(np.float32) if self.temp_var == 'cgdd' else cgdd_seasonal[obs].astype(np.float32)
        if self.normalize_cgdd and self.cgdd_stats is not None:
            obs_cgdd = (obs_cgdd - self.cgdd_stats['mean']) / self.cgdd_stats['std']
        obs_band_vals = band_vals[obs].astype(np.float32)
        if self.band_stats is not None:
            obs_band_vals = (obs_band_vals - self.band_stats['means']) / self.band_stats['stds']

        # return selected observations
        T, C = self.max_seq_len, len(self.bands)

        res_doy = np.zeros(T, dtype= np.float32)
        res_doy[loc] = obs_doy

        res_cgdd = np.zeros(T, dtype= np.float32)
        res_cgdd[loc] = obs_cgdd
        
        res_band_vals = np.zeros((T, C), dtype= np.float32)
        res_band_vals[loc] = obs_band_vals

        mask = np.zeros(T, dtype= bool)
        mask[loc] = True

        anoms = {key: torch.tensor(val[p_idx], dtype= torch.float32) for key, val in y_parcels['anoms'].items()}

        item = {
            'year_idx': y_idx,
            'parcel_id': y_parcels['ids'][p_idx],
            'label': torch.tensor(y_parcels['labels'][p_idx]),
            'n_px': torch.tensor(n_px),
            'doy': torch.from_numpy(res_doy),
            'cgdd': torch.from_numpy(res_cgdd),
            'band_vals': torch.from_numpy(res_band_vals),
            'anom': anoms[self.anom_var],
            'anoms': anoms,
            'mask': torch.from_numpy(mask)
        }

        return item


    @property
    def labels(self):
        return np.concatenate([y['p']['labels'] for y in self.y_data])

    def get_class_counts(self):
        return np.bincount(self.labels, minlength= self.n_classes)

    def get_class_weights(self, beta= 0.9):
        """Calculate class weights using effective number of samples. (beta: effective number hyperparameter)"""
        class_counts = self.get_class_counts()
        
        if beta == 1.0:
            weights = 1.0 / (class_counts + 1e-6)
        else:
            eff = 1.0 - np.power(beta, class_counts)
            eff[eff <= 0] = 1e-6
            weights = (1.0 - beta) / eff
        
        weights[class_counts == 0] = 1e-6
        weights = weights / np.sum(weights) * self.n_classes
        
        return weights.astype(np.float32)
    
    
    def compute_band_stats(self, max_parcels= 50_000, seed= 42):
        samples = np.random.default_rng(seed).choice(len(self), size= min(max_parcels, len(self)), replace= False)

        saved = (self.training, self.band_stats)
        # set training and band_stats to sample raw values
        self.training, self.band_stats = False, None
        try:
            C = len(self.bands)
            s, ss, n_obs = np.zeros(C), np.zeros(C), 0
            for i in samples:
                item = self[int(i)]
                
                mask = item['mask'].numpy()
                if not mask.any():
                    continue
                
                band_vals = item['band_vals'].numpy()[mask].astype(np.float64)

                s += band_vals.sum(axis= 0)
                ss += (band_vals ** 2).sum(axis= 0)
                n_obs += len(band_vals)
        finally:
            self.training, self.band_stats = saved

        if n_obs == 0:
            raise RuntimeError("No valid observations found for computing band statistics.")

        means = s / n_obs
        stds = np.sqrt(np.maximum(ss / n_obs - means ** 2, 1e-8))
        
        return {'means': means.astype(np.float32), 'stds': stds.astype(np.float32), 'from_n_obs': n_obs}

    
    def compute_time_stats(self, t_var, max_timestamps= 20_000, seed= 42):
        samples = np.random.default_rng(seed).choice(len(self), size= min(max_timestamps, len(self)), replace= False)

        if t_var == 'doy':
            saved = (self.training, self.doy_stats)
            self.training, self.doy_stats = False, None
        if t_var == 'cgdd':
            saved = (self.training, self.cgdd_stats)
            self.training, self.cgdd_stats = False, None
        try:
            s, ss, n_obs = 0, 0, 0
            for i in samples:
                item = self[int(i)]
                
                mask = item['mask'].numpy()
                if mask.any():
                    timestamps = item[t_var].numpy()[mask].astype(np.float64)
                    s += timestamps.sum()
                    ss += (timestamps ** 2).sum()
                    n_obs += len(timestamps)
        finally:
            if t_var == 'doy':
                self.training, self.doy_stats = saved
            if t_var == 'cgdd':
                self.training, self.cgdd_stats = saved

        if n_obs == 0:
            raise RuntimeError("No valid observations found for computing time statistics.")
        
        mean = s / n_obs
        std = np.sqrt(np.maximum(ss / n_obs - mean ** 2, 1e-8))
        
        return {'mean': mean, 'std': std, 'from_n_obs': n_obs}