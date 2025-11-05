#!/usr/bin/env python3
import rasterio
import rasterio.warp
import rasterio.enums
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
import argparse
import os

def load_raster(path):
    with rasterio.open(path) as ds:
        data = ds.read(1, masked=True)
        profile = ds.profile
    return data, profile

def reproject_match(src_path, dst_profile):
    # Reads and reprojects src raster to dst_profile grid layout.
    with rasterio.open(src_path) as src:
        dst_data = np.empty((dst_profile['height'], dst_profile['width']), dtype=dst_profile['dtype'])
        rasterio.warp.reproject(
            source=rasterio.band(src, 1),
            destination=dst_data,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_profile['transform'],
            dst_crs=dst_profile['crs'],
            resampling=rasterio.warp.Resampling.bilinear
        )
    return np.ma.masked_array(dst_data, dst_data==src.nodata)

def cosine_taper(dist, buffer):
    # Normalized distance
    x = np.clip(dist / buffer, 0, 1)
    # Cosine taper: 1 at dist=0 → 0 at dist>=buffer
    return 0.5 * (1 + np.cos(np.pi * x))

def main(ddm_path, emodnet_path, out_path, buffer_cells, smooth_sigma):

    # --- Load DDM (defines target grid) ---
    print(f"📥 Loading DDM from {ddm_path}...")
    ddm, profile = load_raster(ddm_path)
    nodata = profile.get("nodata", -9999)
    print(f"DDM grid: {profile['width']} x {profile['height']} cells")
    print(f"DDM nodata value: {nodata}")

    # --- Reproject EMODnet onto DDM grid ---
    print(f"📥 Reprojecting EMODnet from {emodnet_path}...")
    emod = reproject_match(emodnet_path, profile)


    # Ensure masks
    print("🔍 Preparing data...")
    ddm = np.ma.masked_array(ddm, np.isnan(ddm) | (ddm==nodata))
    emod = np.ma.masked_array(emod, np.isnan(emod) | (emod==nodata))
    emod = -emod

    # ------------------------------
    # Build signed-distance weight
    # ------------------------------
    # ddm_mask: True where DDM has data
    ddm_mask  = ~ddm.mask
    emod_mask = ~emod.mask  # after bias correction

    # Distance to the *other* class
    dist_inside  = distance_transform_edt(~ddm_mask)  # >0 inside DDM, 0 outside
    dist_outside = distance_transform_edt(ddm_mask)   # 0 inside, >0 outside

    # Signed distance: positive inside, negative outside
    signed = dist_inside - dist_outside

    # Map signed distance to [0,1] with a cosine ramp over ±buffer_cells
    # s <= -B  -> w=0   (pure EMOD outside)
    # s >= +B  -> w=1   (pure DDM inside)
    t = np.clip((signed + buffer_cells) / (2.0 * buffer_cells), 0.0, 1.0)
    w = 0.5 - 0.5 * np.cos(np.pi * t)  # smoothstep-like (cosine)

    # ------------------------------
    # Blend ONLY where both are valid
    # ------------------------------
    both = ddm_mask & emod_mask
    only_ddm  = ddm_mask & ~emod_mask
    only_emod = emod_mask & ~ddm_mask

    merged = np.empty_like(ddm.filled(np.nan), dtype=np.float64)
    merged[both]      = w[both] * ddm.data[both] + (1.0 - w[both]) * emod.data[both]
    merged[only_ddm]  = ddm.data[only_ddm]
    merged[only_emod] = emod.data[only_emod]

    # Optional: light smoothing only across the seam band
    seam = (t > 0.0) & (t < 1.0)
    merged_smoothed = merged.copy()
    merged_smoothed[seam] = gaussian_filter(merged, sigma=smooth_sigma)[seam]

    # Enforce ocean-negative convention (no tiny positive “islands”)
#    merged_smoothed = np.minimum(merged_smoothed, 0.0)


    # --- Write output ---
    print(f"📤 Writing output to {out_path}...")
    profile.update(dtype='float32', nodata=nodata, compress='deflate')
    with rasterio.open(out_path, 'w', **profile) as ds:
        ds.write(merged_smoothed.astype('float32'), 1)

#    with rasterio.open("/home/ole/tmp/dist.tif", 'w', **profile) as ds:
#        ds.write(dist.astype('float32'), 1)


    print(f"✅ Wrote seamless merged bathymetry → {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Blend DDM and EMODnet bathymetry.")
    parser.add_argument("--ddm", required=True, help="DDM50 raster (GeoTIFF)")
    parser.add_argument("--emod", required=True, help="EMODnet raster (GeoTIFF)")
    parser.add_argument("--out", required=True, help="Output raster path (GeoTIFF)")
    parser.add_argument("--buffer", type=int, default=200, help="Blend width in grid cells")
    parser.add_argument("--sigma", type=float, default=2.0, help="Gaussian smoothing sigma")
    args = parser.parse_args()

    main(args.ddm, args.emod, args.out, args.buffer, args.sigma)
