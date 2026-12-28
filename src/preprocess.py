import argparse
import os
import json
import tarfile
import calendar

import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc


CL_KEYS = ['climate_cell_e_epsg2056', 'climate_cell_n_epsg2056']
CL_DATA = ['TabsD', 'gdd', 'cgdd', 'cgdd_seasonal']
P_DATA  = ['parcel_id', 'n_px', 'mean_purity', 'overlay_flag', 'cell_idx', 'label']

def build_window(year):
    return (f'{year-1}-09-01', f'{year}-11-30')

def season_starts(year, window): 
    return pd.to_datetime([window[0], f'{year-1}-12-01', f'{year}-03-01', f'{year}-06-01', f'{year}-09-01']).to_numpy()

def leap_index(year):
    return (pd.Timestamp(f'{year}-03-01') - pd.Timestamp(build_window(year)[0])).days - int(calendar.isleap(year))

def season_windows(year, window):
    starts = (season_starts(year, window) - np.datetime64(window[0])) // np.timedelta64(1, 'D')
    return [slice(start, end) for start, end in zip(starts, [*starts[1:], None])]




def read_parquet_from_tar(tar, root, parquet_path, columns= None):
    """Read a Parquet file from a TAR archive."""
    member = tar.extractfile(f'{root}/{parquet_path}')
    if member is None:
        raise FileNotFoundError(f'Could not find {parquet_path} in TAR archive.')
    with member:
        return pd.read_parquet(member, columns= columns, engine= 'pyarrow')

def batch_parquet(tar, root, parquet_path, columns= None, batch_size= 2_000_000):
    member = tar.extractfile(f'{root}/{parquet_path}')
    if member is None:
        raise FileNotFoundError(f'Could not find {parquet_path} in TAR archive.')
    with member:
        pf = pq.ParquetFile(member)
        yield from pf.iter_batches(batch_size= batch_size, columns= columns)

def arrow_to_numpy(arr, dtype= None):
    """Convert Arrow array to NumPy."""
    res = arr.to_numpy(zero_copy_only= False)
    return res if dtype is None else res.astype(dtype, copy= False)


def map_lnf_codes_to_labels(label_sheet_file, label_col= 'Crop_Label'):
    """Create mappings from label sheet."""

    # load label sheet file and remove excluded rows
    label_sheet = pd.read_excel(label_sheet_file)
    if 'Exclude' in label_sheet.columns:
        label_sheet = label_sheet[label_sheet['Exclude'] != True]

    # map labels to integer ids
    label_map = {label: i+1 for i, label in enumerate(label_sheet[label_col].unique())}
    n_classes = len(label_map) + 1

    # assign integers to LNF codes
    target_map = {0: 0, -1: 0}
    for _, row in label_sheet.iterrows():
        target_map[int(row['LNF_code'])] = label_map[row[label_col]]

    return label_map, target_map, n_classes


def build_climate_lookup_table(cl, year, window, n_days, t_var= 'TabsD', t_base= 0.0):
    """Build climate data lookup table (cells, days, CL_DATA) by MeteoSwiss 1 km grid cell and date."""
    # pivot temperature to (cells, days) such that cells are sorted by key and columns are days
    temp = cl.pivot(index= CL_KEYS, columns= 'date', values= t_var)
    temp = temp.reindex(columns= pd.date_range(*window))
    cells = temp.index.to_frame(index= False)
    cells['cell_idx'] = np.arange(len(cells))
    temp = temp.to_numpy(dtype= np.float64)
    assert temp.shape[1] == n_days

    gdd = np.maximum(temp - t_base, 0.0)
    missing = np.isnan(gdd)

    def cumulate(x):
        res = np.nancumsum(x, axis= 1)
        res[np.isnan(x)] = np.nan
        return res

    cgdd = cumulate(gdd)
    cgdd_seasonal = np.concatenate([cumulate(gdd[:, season]) for season in season_windows(year, window)], axis= 1)

    # flag border cells (cells on the Swiss national border may have no climate data)
    cells['has_cl_data'] = ~missing.any(axis= 1)

    tab = np.stack([temp, gdd, cgdd, cgdd_seasonal], axis= -1).astype(np.float32)

    return tab, cells

def build_anomalies(args):
    """
    Daily temperature and GDD anomalies (n_cells, n_days) and seasonal GDD anomalies (n_cells, 5).
    temp_anom, gdd_anom: day minus the multi-year mean of that calendar day (Feb 29 uses Feb 28) per cell.
    gdd_seasonal_anom:   season mean of gdd_anom per cell.
    """
    def calendar_index(year):
        start, end = build_window(2019)
        idx = np.arange((pd.Timestamp(end) - pd.Timestamp(start)).days + 1)
        if calendar.isleap(year):
            i = leap_index(year)
            idx = np.insert(idx, i, i - 1)
        return idx

    def load_table(year):
        return np.load(os.path.join(args.cache_dir, str(year), 'cl_table.npy'), mmap_mode= 'r')

    temp_idx, gdd_idx = CL_DATA.index('TabsD'), CL_DATA.index('gdd')

    ref, temp_sum, gdd_sum = None, 0.0, 0.0
    for year in args.years:
        cells = pd.read_parquet(os.path.join(args.cache_dir, str(year), 'cells.parquet'), columns= CL_KEYS)
        if ref is None:
            ref = cells
        assert ref.equals(cells), "Cell indexes are not consistent across years."

        cl_table = load_table(year)
        days = np.arange(cl_table.shape[1])
        if calendar.isleap(year):
            days = np.delete(days, leap_index(year))
        temp_sum = temp_sum + cl_table[:, days, temp_idx].astype(np.float64)
        gdd_sum  = gdd_sum  + cl_table[:, days, gdd_idx].astype(np.float64)
    temp_clim = (temp_sum / len(args.years)).astype(np.float32)
    gdd_clim  = (gdd_sum  / len(args.years)).astype(np.float32)

    for year in args.years:
        cl_table = load_table(year)
        idx = calendar_index(year)

        temp_anom = cl_table[:, :, temp_idx] - temp_clim[:, idx]
        gdd_anom  = cl_table[:, :, gdd_idx]  - gdd_clim[:, idx]

        gdd_anom_no_leap = np.delete(gdd_anom, leap_index(year), axis= 1) if calendar.isleap(year) else gdd_anom
        seasons = season_windows(2019, build_window(2019))
        gdd_seasonal_anom = np.stack([gdd_anom_no_leap[:, season].mean(axis= 1) for season in seasons], axis= 1)

        out_path = os.path.join(args.cache_dir, str(year))
        np.save(os.path.join(out_path, 'temp_anom.npy'), temp_anom)
        np.save(os.path.join(out_path, 'gdd_anom.npy'), gdd_anom)
        np.save(os.path.join(out_path, 'gdd_seasonal_anom.npy'), gdd_seasonal_anom)


def process_obs_batch(b, kept_ids, window, n_days):
    # map parcel ids to index in kept ids, -1 if parcel was dropped
    p_idx = arrow_to_numpy(
        pc.fill_null(pc.index_in(b.column('parcel_id'), value_set= kept_ids), -1),
        dtype= np.int32
    )

    # map dates to day index starting from window start
    dates = arrow_to_numpy(pc.cast(b.column('date'), pa.date32()))
    d_idx = (dates - np.datetime64(window[0])).astype(np.int16)


    # kept parcel identifier
    keep = (p_idx >= 0) & (d_idx >= 0) & (d_idx < n_days)

    return p_idx, keep, d_idx


def load_and_cache_year(tar, year, args, target_map, acq_types, s2_bands):
    out_path = os.path.join(args.cache_dir, str(year))
    os.makedirs(out_path, exist_ok= True)
    os.makedirs(os.path.join(out_path, 'observations'), exist_ok= True)

    window = build_window(year)
    n_days = (pd.Timestamp(window[1]) - pd.Timestamp(window[0])).days + 1

    
    # ------ Daily climate data ------------------------------------ #

    # load climate_daily data in window
    cl = pd.concat([
        read_parquet_from_tar(tar, args.tar_root, f'climate_daily/{y}.parquet', columns= [*CL_KEYS, 'date', args.t_var])
        for y in (year - 1, year)
    ], ignore_index= True)
    cl['date'] = pd.to_datetime(cl['date'])
    cl = cl[(cl['date'] >= window[0]) & (cl['date'] <= window[1])]

    # build and save climate lookup table
    cl_tab, cells = build_climate_lookup_table(cl, year, window, n_days, args.t_var, args.t_base)
    np.save(os.path.join(out_path, 'cl_table.npy'), cl_tab)
    cells.to_parquet(os.path.join(out_path, 'cells.parquet'), index= False)


    # ------ Parcels ------------------------------------ #

    p = read_parquet_from_tar(tar, args.tar_root, f'parcels/{year}.parquet')
    # merge cells for climate lookup
    p = p.merge(cells, on= [*CL_KEYS], how= 'left', validate= 'm:1')
    assert p['cell_idx'].notna().all()
    # get labels
    p['label'] = p['lnf_code'].map(target_map).fillna(-1).astype(np.int32)

    # drop parcels and reindex
    p = p[(p['drop_reason'] == 'none') & (p['n_px'] > 0) & (p['label'] != -1) & (p['has_cl_data'])]
    p = p.reset_index(drop= True)
    kept_ids = pa.array(p['parcel_id'].to_numpy(), type= pa.string())  # already unique since parcel_id is unique
    n_parcels = len(p)

    p[P_DATA].to_parquet(os.path.join(out_path, 'parcels.parquet'), index= False)


    # ------ Observations ------------------------------------ #

    # get number of observations per parcel
    p_n_obs = np.zeros(n_parcels, dtype= np.int64)
    for b in batch_parquet(tar, args.tar_root, f'observations/{year}.parquet', ['parcel_id', 'date']):
        p_idx, keep, _ = process_obs_batch(b, kept_ids, window, n_days)
        p_n_obs += np.bincount(p_idx[keep], minlength= n_parcels)
    
    p_obs_start = np.concatenate(([0], np.cumsum(p_n_obs)), dtype= np.int64)
    n_obs = int(p_n_obs.sum())

    # initialize memory maps for storing observation data
    mm_d_idx = np.lib.format.open_memmap(os.path.join(out_path, 'observations/d_idx.npy'), mode= 'w+', 
                                         dtype= np.int16, shape= (n_obs,))
    mm_n_clr = np.lib.format.open_memmap(os.path.join(out_path, 'observations/n_clear_px.npy'), mode= 'w+', 
                                         dtype= np.int32, shape= (n_obs,))
    mm_bands = {acq_type: np.lib.format.open_memmap(os.path.join(out_path, f'observations/s2_bands_{acq_type}.npy'), mode= 'w+', 
                                                    dtype= np.float32, shape= (n_obs, len(args.bands))) 
                for acq_type in acq_types}
    mms = (mm_d_idx, mm_n_clr, *mm_bands.values())

    # track number of observations written so far per parcel
    p_obs_written = np.zeros(n_parcels, dtype= np.int64)
    # fill memory maps
    for b in batch_parquet(tar, args.tar_root, f'observations/{year}.parquet', ['parcel_id', 'date', 'n_clear_px'] + s2_bands):
        p_idx, keep, d_idx = process_obs_batch(b, kept_ids, window, n_days)
        
        if not keep.any():
            continue
        b = b.filter(pa.array(keep))
        p_idx, d_idx = p_idx[keep], d_idx[keep]

        # get parcel index locations after stable sorting parcel index: [0, 2, 1, 0, 0, 2] -> [0, 3, 4, 2, 1, 5]
        b_sort_locs = np.argsort(p_idx, kind= 'stable')
        # stable sort parcel index
        b_p = p_idx[b_sort_locs]

        # location of first instance for each parcel index
        starts = np.concatenate(([0], np.flatnonzero(np.diff(b_p)) + 1))
        # number of observations for each parcel index
        lens = np.diff(np.concatenate((starts, [len(b_p)])))
        # position of observations within respective parcel index: [0, 0, 0, 1, 2, 2] -> [0, 1, 2, 0, 0, 1]
        local_pos = np.arange(len(b_p)) - np.repeat(starts, lens)

        # get memory-map write locations
        write_locs = p_obs_start[b_p] + p_obs_written[b_p] + local_pos
        # write to memory-maps
        mm_d_idx[write_locs] = d_idx[b_sort_locs]
        mm_n_clr[write_locs] = arrow_to_numpy(b.column('n_clear_px'), dtype= np.int32)[b_sort_locs]
        for acq_type in acq_types:
            mm_bands[acq_type][write_locs] = np.stack([
                arrow_to_numpy(b.column(f's2_{band}_{acq_type}'), dtype= np.float32)
                for band in args.bands
            ], axis= 1)[b_sort_locs]
        
        # update observations written per parcel
        p_obs_written[b_p[starts]] += lens
    
    assert (p_obs_written == p_n_obs).all(), "Missing observations in write."
    for mm in mms:
        mm.flush()
    np.save(os.path.join(out_path, 'observations/parcel_starts.npy'), p_obs_start)

    meta = {
        'year': year,
        'window': window,
        'n_days': n_days,
        'n_parcels': n_parcels,
        'n_obs': n_obs,
        'n_cells': len(cells)
    }
    with open(os.path.join(out_path, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent= 2)


def main(args):
    label_map, target_map, n_classes = map_lnf_codes_to_labels(args.label_sheet, args.label_col)
    with open(os.path.join(args.cache_dir, 'label_map.json'), 'w') as f:
        json.dump(label_map, f)

    acq_types = ['clear'] if args.only_clear_px else ['clear', 'all']
    s2_bands = [f's2_{band}_{acq_type}' for band in args.bands for acq_type in acq_types]
    with tarfile.open(args.tar, 'r') as tar:
        for year in args.years:
            load_and_cache_year(tar, year, args, target_map, acq_types, s2_bands)

    build_anomalies(args)

    meta = {
        'years': args.years,
        'labels': {
            'source_col': args.label_col,
            'background_label': 0,
            'n_classes': n_classes
        },
        'acq_types': acq_types,
        'bands': args.bands,
        't_var': args.t_var,
        't_base': args.t_base,
        'cl_data': CL_DATA,
        'p_data': P_DATA
    }
    with open(os.path.join(args.cache_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent= 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--tar', type= str, default= f'data/SwissCrop25-ParcelTS.tar', 
                        help= "Path to SwissCrop25 TAR archive.")
    parser.add_argument('--tar_root', type= str, default= 'SwissCrop25-ParcelTS')
    parser.add_argument('--label_sheet', type= str, default= f'data/SwissCrop25_label_sheet.xlsx',
                        help= "Path to SwissCrop25 label sheet file.")
    parser.add_argument('--label_col', type= str, default= 'Crop_Label',
                        help= "Column in label sheet file for describing crop labels.")
    parser.add_argument('--years', type= int, nargs= '+', default= list(range(2019, 2026)))
    parser.add_argument('--t_var', type= str, default= 'TabsD',
                        help= "Temperature reference variable.")
    parser.add_argument('--t_base', type= float, default= 0.0,
                        help= "Base temperature for computing GDD.")
    parser.add_argument('--bands', type= str, nargs= '+', 
                        default= ['B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12'])
    parser.add_argument('--only_clear_px', action= 'store_true',
                        help= "Only include cloud-free observations.")
    parser.add_argument('--cache_dir', type= str, default= 'data/cache/',
                        help= "Output directory for caches.")
    args = parser.parse_args()
    
    os.makedirs(args.cache_dir, exist_ok= True)
    main(args)