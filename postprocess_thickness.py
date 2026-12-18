#!/usr/bin/env python3
"""Post-processing of the final state of an IGM relaxation run: thickness-dependent smoothing and a margin taper.

Thickness before post-processing:  H = usurf(t = 0) − topg(t = end) inside the ice mask, clipped at 0; 0 outside.

1. Smoothing by thickness. Each ice cell becomes a Gaussian-weighted mean of the ice cells around it, with a width
   sigma = ALPHA × its own smoothed thickness (solved per cell, see smooth_by_thickness). Only ice cells take part
   (normalised convolution), so the zero thickness outside the mask does not pull the margin down; the margin is
   left to step 2.
2. Margin taper. The smoothed thickness is multiplied by the quarter ellipse f = sqrt(t (2 − t)), t = min(d / W, 1),
   with d the distance from the cell centre to the glacier outline and W = TAPER × sqrt(glacier area): f rises from
   0 at the outline to 1 at distance W. Near the outline f ≈ sqrt(2 d / W), the shape of a plastic ice margin
   (thickness ∝ sqrt(distance)); at W it joins the interior with zero slope.
3. Minimum thickness: H_MIN inside the mask; 0 outside.

Final bed = usurf(t = 0) − thickness, so it never lies above the initial surface (the input DEM on the model grid).

  python postprocess_thickness.py RUN_DIR [RUN_DIR ...] --out DIR [--inputs DIR ...] [--alpha A] [--taper T]

RUN_DIR holds output.nc (e.g. sweeps_sarek_region/sarek_region_with_sarek/0000/RGI60-08.00019). Writes per run
DIR/<RGI id>_thickness.tif and DIR/<RGI id>_bed.tif on the model grid, in the CRS of the run's IGM input file (found
in the --inputs folders; default data/input_files and data/input_files_sarek of the repository), and prints the taper
width, the volume and, where there is radar, the bed misfit before and after.
"""
import argparse
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from rasterio.transform import from_origin
from scipy import ndimage

ALPHA = 0.5     # smoothing width = ALPHA × local thickness (Gaussian sigma); 0.5 fits radar better than 1 on the
                #   reference and Sarek radar glaciers
TAPER = 0.1     # taper width = TAPER × sqrt(glacier area); 0.10-0.12 leave no bed bias against radar 30-150 m
                #   from the outline on the 8 calibration glaciers (5 parameter sets each)
H_MIN = 1.0     # minimum thickness inside the ice mask (m)
STEP = 0.5      # spacing of the precomputed smoothing widths (cells)
REPO = Path(__file__).resolve().parent
INPUT_DIRS = [REPO / "data" / "input_files", REPO / "data" / "input_files_sarek"]   # default of --inputs


def gauss_in_mask(h, mask, sigma_cells):
    """Gaussian mean of h over the ice cells only (0 outside the mask)."""
    m = mask.astype(float)
    num = ndimage.gaussian_filter(h * m, sigma_cells, mode="constant")
    den = ndimage.gaussian_filter(m, sigma_cells, mode="constant")
    return np.where(mask, num / np.where(den > 0, den, 1.0), 0.0)


def smooth_by_thickness(h, mask, dx, alpha=ALPHA):
    """Per ice cell, the Gaussian mean S(sigma) of h whose width is alpha × the result: S(sigma) = sigma / alpha.
    Returns the smoothed thickness and sigma (m).

    S is precomputed for sigma = 0, STEP, 2·STEP, ... cells (S(0) = h) and taken as linear in between; each cell is
    then solved on its own, no iteration. S(0) = h >= 0 and S never exceeds max(h), so S(sigma) = sigma / alpha has a
    solution below alpha × max(h). Where it has several, the largest is taken: an ice-free cell amid ice thicker than
    about a cell width is consistent both with no smoothing (0 m) and with a sigma of about the surrounding
    thickness, and is filled. Ice thinner than about half a cell width is hardly smoothed (sigma < STEP)."""
    if alpha == 0:
        return np.where(mask, h, 0.0), np.zeros_like(h)
    levels = np.arange(0.0, alpha * h[mask].max() / dx + 2 * STEP, STEP)             # sigma (cells)
    S = np.stack([np.where(mask, h, 0.0)] + [gauss_in_mask(h, mask, s) for s in levels[1:]])
    g = S - (levels * dx / alpha)[:, None, None]       # S(sigma) − sigma / alpha (m): >= 0 first, < 0 last
    k = len(levels) - 1 - np.argmax(g[::-1] >= 0, axis=0)            # last level with g >= 0
    gk = np.take_along_axis(g, k[None], 0)[0]
    gk1 = np.take_along_axis(g, k[None] + 1, 0)[0]
    sigma = (levels[k] + STEP * gk / (gk - gk1)) * dx                  # g = 0, linear between levels k and k + 1
    return np.where(mask, sigma / alpha, 0.0), np.where(mask, sigma, 0.0)


def margin_taper(mask, dx, taper=TAPER):
    """Taper factor f (0 at the outline, 1 from distance W inwards) and W (m)."""
    d = ndimage.distance_transform_edt(mask) * dx - dx / 2      # cell centre to the outline (m), dx/2 at the edge
    width = taper * np.sqrt(mask.sum() * dx * dx)
    t = np.clip(d / width, 0, 1)
    return np.where(mask, np.sqrt(t * (2 - t)), 0.0), width


def postprocess(usurf0, topg, mask, dx, alpha=ALPHA, taper=TAPER, h_min=H_MIN):
    """Post-processed thickness and bed, and a dict with the intermediate fields."""
    h = np.where(mask, np.maximum(usurf0 - topg, 0.0), 0.0)
    hs, sigma = smooth_by_thickness(h, mask, dx, alpha)
    f, width = margin_taper(mask, dx, taper)
    thk = np.where(mask, np.maximum(hs * f, h_min), 0.0)
    return thk, usurf0 - thk, dict(h_raw=h, h_smooth=hs, sigma=sigma, taper=f, width=width)


def describe(alpha=ALPHA, taper=TAPER, width=None):
    """One-line description of the post-processing, for GeoTIFF tags."""
    w = f" = {width:.0f} m" if width is not None else ""
    return (f"smoothing sigma = {alpha} x local thickness; margin taper sqrt(t (2 - t)), t = min(d/W, 1), d distance "
            f"to the outline, W = {taper} x sqrt(glacier area){w}; minimum thickness {H_MIN} m")


def write_tif(path, z, x, y, crs_wkt, tags, description):
    """z on the (y, x) cell-centre grid of the model, y ascending or descending; written north up."""
    dx, dy = float(x[1] - x[0]), float(abs(y[1] - y[0]))
    if y[0] < y[-1]:
        z = z[::-1]
    prof = dict(driver="GTiff", height=z.shape[0], width=z.shape[1], count=1, dtype="float32", crs=crs_wkt,
                transform=from_origin(float(x[0]) - dx / 2, float(max(y[0], y[-1])) + dy / 2, dx, dy),
                compress="deflate", predictor=3, nodata=None)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(z.astype("float32"), 1)
        dst.update_tags(**tags)
        dst.set_band_description(1, description)
        dst.update_tags(1, units="m")


def load(rdir):
    """Initial surface, final bed, ice mask, grid and radar bed of a run (output.nc)."""
    with xr.open_dataset(rdir / "output.nc") as ds:
        d = dict(usurf0=ds.usurf.isel(time=0).values.astype(float),
                 topg=ds.topg.isel(time=-1).values.astype(float),
                 mask=ds.icemask.isel(time=0).values > 0.5,
                 topgobs=ds.topgobs.isel(time=0).values.astype(float),
                 x=ds.x.values.astype(float), y=ds.y.values.astype(float), time=float(ds.time[-1]))
    dx, dy = d["x"][1] - d["x"][0], abs(d["y"][1] - d["y"][0])
    assert abs(dx - dy) < 1e-3 * dx, f"{rdir}: cells not square ({dx} x {dy})"
    d["dx"] = dx
    return d


def input_file(rid, x, y, dirs=INPUT_DIRS):
    """The IGM input file of this glacier on this grid (for the CRS)."""
    for d in dirs:
        f = d / f"{rid}_input.nc"
        if f.exists():
            with xr.open_dataset(f) as inp:
                if inp.x.size == x.size and inp.y.size == y.size and np.allclose(inp.x, x) and np.allclose(inp.y, y):
                    return f
    raise SystemExit(f"{rid}: no input file on the grid of this run in {[str(d) for d in dirs]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="run directories with output.nc")
    ap.add_argument("--out", type=Path, required=True, help="directory for the GeoTIFFs")
    ap.add_argument("--inputs", type=Path, nargs="+", default=INPUT_DIRS,
                    help="folders with the IGM input files <RGI id>_input.nc, for the CRS "
                         "(default: data/input_files data/input_files_sarek of the repository)")
    ap.add_argument("--alpha", type=float, default=ALPHA, help=f"smoothing width / thickness (default {ALPHA})")
    ap.add_argument("--taper", type=float, default=TAPER, help=f"taper width / sqrt(area) (default {TAPER})")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for rdir in a.runs:
        rid = rdir.resolve().name
        d = load(rdir)
        thk, bed, info = postprocess(d["usurf0"], d["topg"], d["mask"], d["dx"], a.alpha, a.taper)
        area = d["mask"].sum() * d["dx"] ** 2
        line = (f"{rid}  dx {d['dx']:4.0f} m  area {area / 1e6:6.3f} km2  taper width {info['width']:5.0f} m  "
                f"volume {info['h_raw'].sum() * d['dx'] ** 2 / 1e9:.4f} -> "
                f"{thk.sum() * d['dx'] ** 2 / 1e9:.4f} km3")
        obs = d["mask"] & np.isfinite(d["topgobs"])
        if obs.any():
            r0 = (d["usurf0"] - info["h_raw"])[obs] - d["topgobs"][obs]       # bed capped at the surface
            r1 = bed[obs] - d["topgobs"][obs]
            line += (f"  bed vs radar (n {obs.sum()}): RMSE {np.sqrt(np.mean(r0 ** 2)):.1f} -> "
                     f"{np.sqrt(np.mean(r1 ** 2)):.1f} m, bias {r0.mean():+.1f} -> {r1.mean():+.1f} m")
        print(line)
        with xr.open_dataset(input_file(rid, d["x"], d["y"], a.inputs)) as inp:
            wkt, datum = inp.spatial_ref.attrs["crs_wkt"], inp.attrs.get("vertical_datum", "")
        tags = dict(rgi6_id=rid, run=str(rdir.resolve()), relaxation_years=f"{d['time']:.0f}", vertical_datum=datum,
                    postprocessing=describe(a.alpha, a.taper, info["width"]))
        write_tif(a.out / f"{rid}_thickness.tif", thk, d["x"], d["y"], wkt,
                  dict(tags, quantity="ice thickness, post-processed from initial surface - final bed"),
                  "ice thickness (m)")
        write_tif(a.out / f"{rid}_bed.tif", bed, d["x"], d["y"], wkt,
                  dict(tags, quantity="bed elevation = initial surface (input DEM) - post-processed thickness"),
                  "bed elevation (m)")


if __name__ == "__main__":
    main()
