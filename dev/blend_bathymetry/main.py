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
    # 1. Compute vertical offset bias
    # ------------------------------
    overlap_mask = ~ddm.mask & ~emod.mask

    if overlap_mask.sum() == 0:
        raise RuntimeError("No overlapping data; cannot compute vertical bias")

    # Bias estimate
    bias = np.mean(ddm[overlap_mask] - emod[overlap_mask])
    print(f"📏 Estimated vertical bias (DDM - EMOD): {bias:.3f} m")

    # Apply bias correction: put EMOD into DVR90-like frame
    emod = emod + bias

    # --- Distance transform mask ---
    # ddm_mask = True where DDM available
    print("🔍 Computing distance transform...")
    ddm_mask = ~ddm.mask

    # Distance from DDM interior to exterior
    print("   - Distance from DDM interior to exterior...")
    dist = distance_transform_edt(~ddm_mask)

    # Compute weights
    print("   - Computing blending weights...")
    w = cosine_taper(dist, buffer_cells)

    # --- Blend ---
    print("🔍 Merging datasets...")
    merged = w * ddm.filled(0) + (1 - w) * emod.filled(0)

    # --- Slight smoothing only in seam region ---
    print("🔍 Smoothing seam region...")
    seam = (w > 0) & (w < 1)
    merged_smoothed = merged.copy()
    merged_smoothed[seam] = gaussian_filter(merged, sigma=smooth_sigma)[seam]

    # --- Write output ---
    print(f"📤 Writing output to {out_path}...")
    profile.update(dtype='float32', nodata=nodata, compress='deflate')
    with rasterio.open(out_path, 'w', **profile) as ds:
        ds.write(merged_smoothed.astype('float32'), 1)

    print(f"✅ Wrote seamless merged bathymetry → {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Blend DDM and EMODnet bathymetry.")
    parser.add_argument("--ddm", required=True, help="DDM50 raster (GeoTIFF)")
    parser.add_argument("--emod", required=True, help="EMODnet raster (GeoTIFF)")
    parser.add_argument("--out", required=True, help="Output raster path (GeoTIFF)")
    parser.add_argument("--buffer", type=int, default=30, help="Blend width in grid cells")
    parser.add_argument("--sigma", type=float, default=2.0, help="Gaussian smoothing sigma")
    args = parser.parse_args()

    main(args.ddm, args.emod, args.out, args.buffer, args.sigma)
