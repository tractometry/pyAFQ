"""MK-Curve correction of implausible DKI voxels.

Zhang F, Ning L, O'Donnell LJ, Pasternak O. MK-curve - Characterizing the
relation between mean kurtosis and alterations in the diffusion MRI signal.
NeuroImage 196 (2019): 68-80.

Python implementation written with assistance from Claude (Anthropic),
reviewed and tested by John Kruper.

License: this file is a modified version of MK-Curve
(https://github.com/zhangfanmark/MK-Curve, Fan Zhang, The Brigham and
Women's Hospital, Inc.); it is not the original MK-Curve software. All or
portions of this licensed product (such portions are the "Software") have
been obtained under license from The Brigham and Women's Hospital, Inc. and
are subject to the terms and conditions in LICENSE_MKCURVE.txt, located
next to this file.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from dipy.core.gradients import gradient_table
from dipy.data import get_sphere
from dipy.reconst.dki import design_matrix
from scipy.ndimage import convolve
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

__all__ = ["mkcurve_correct"]

# Bounds from dipy.reconst.dki (DiffusionKurtosisFit.mk); -3/7 is the
# analytical spherical-pore lower limit (Jensen 2005).
MIN_MK, MAX_MK = -3.0 / 7, 10.0


def _mk_curves(
    signals, dmat, syn, n_threads=1, tile=4096, min_log_weight=-600.0, progress=True
):
    """MK for every voxel (rows of signals, b0 in column 0) at each synthetic b0."""
    scale = np.sqrt((dmat**2).sum(0))
    dmat = dmat / scale  # equilibrate columns: keeps the normal equations stable
    hat = dmat @ np.linalg.pinv(dmat)  # log OLS-predicted signal = log_sig @ hat.T
    dmat2 = (dmat[:, :, None] * dmat[:, None, :]).reshape(len(dmat), -1)
    dirs = get_sphere(name="repulsion200").vertices
    dir_dmat = design_matrix(
        gradient_table(np.ones(len(dirs)), bvecs=dirs, b0_threshold=0)
    )
    dt_proj = -dir_dmat[:, :6] / scale[:6]
    kt_proj = 6 * dir_dmat[:, 6:21] / scale[6:21]
    log_syn = np.log(syn)
    out = np.empty((len(syn), len(signals)))
    tiles = range(0, len(signals), tile)
    pbar = tqdm(
        total=len(tiles) * len(syn), desc="MK-Curve sweep", disable=not progress
    )

    def sweep(start):
        log_sig = np.log(np.maximum(signals[start : start + tile], np.finfo(float).eps))
        log_sig[:, 0] = 0.0
        pred0 = log_sig @ hat.T  # only b0 changes; adds log_b0 * hat[:, 0] below
        for idx, log_b0 in enumerate(log_syn):
            log_sig[:, 0] = log_b0
            pred = pred0 + log_b0 * hat[:, 0]
            # Clamp avoids subnormals that slow numpy solve
            weights = np.exp(
                np.maximum(2 * (pred - pred.max(1, keepdims=True)), min_log_weight)
            )
            lhs = (weights @ dmat2).reshape(-1, 22, 22)
            rhs = ((weights * log_sig) @ dmat)[..., None]
            try:
                fit = np.linalg.solve(lhs, rhs)[..., 0]
            except np.linalg.LinAlgError:
                fit = (np.linalg.pinv(lhs) @ rhs)[..., 0]
            out[idx, start : start + tile] = (
                (fit[:, 6:21] @ kt_proj.T) / (fit[:, :6] @ dt_proj.T) ** 2
            ).mean(1)
            pbar.update()

    # NumPy releases the GIL in matmul, exp and solve; pin BLAS to 1 thread/worker.
    with threadpool_limits(1), ThreadPoolExecutor(n_threads) as pool:
        for _ in pool.map(sweep, tiles):
            pass
    pbar.close()
    return out


def _detect(mk, b0, syn, th):
    """abnormal_voxel_detection.m, vectorised. Returns (flag, corrected b0)."""
    ns = len(mk)
    mk = np.where(mk > MAX_MK, MIN_MK, mk)
    neg = (mk < 0)[::-1]
    first = np.where(neg.any(0), neg.argmax(0) + 1, ns)
    first[first == 1] = ns
    pos_zero = ns - first + 1  # 0-based index of zero-MK b0
    mk[np.arange(ns)[:, None] < pos_zero] = 0.0
    pos_max = np.argmax(np.where(np.isnan(mk), -np.inf, mk), 0)
    zero_b0, max_b0 = syn[pos_zero], syn[pos_max]
    flag = b0 <= zero_b0 * (1 - th) + max_b0 * th
    first_gt = np.searchsorted(syn, b0, side="right")  # unusual curve shapes
    flag |= (pos_max - pos_zero <= 2) & (first_gt < ns) & (first_gt <= pos_max + 6)
    return flag, np.where(flag, zero_b0 * (1 - th) + max_b0 * th, b0)


def _fill_nonpositive(data, mask):
    """Replace in-mask values <= 0 or NaN by the mean of valid 26-neighbours."""
    kernel = np.ones((3, 3, 3))
    kernel[1, 1, 1] = 0
    for vol in np.moveaxis(data, -1, 0):
        bad = mask & ~(vol > 0)
        if bad.any():
            ok = np.where(vol > 0, vol, 0.0)
            count = convolve((vol > 0).astype(float), kernel, mode="constant")
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = convolve(ok, kernel, mode="constant") / count
            vol[bad] = np.where(count > 0, mean, vol)[bad]
    return data


def mkcurve_correct(data, gtab, mask, threshold=0.5, syn_b0=None, n_threads=1):
    """Correct implausible DKI voxels with MK-Curve.

    Parameters
    ----------
    data : 4D array of DWIs.
    gtab : GradientTable.
    mask : 3D boolean brain mask.
    threshold : float, MK-Curve's lambda (0.5 recommended).
    syn_b0 : 1D array of synthetic b0 values. Default, as in MK-Curve: from
        0.1x to 2x the mean in-mask b0 in about 200 steps.

    Returns
    -------
    data : 4D float array: [mean b0 (corrected), non-b0 volumes].
    gtab : GradientTable matching the returned data.
    flagged : 3D boolean array of corrected voxels.
    """
    mask = np.asarray(mask, bool)
    b0s = gtab.b0s_mask
    out = np.concatenate(
        [data[..., b0s].mean(-1, keepdims=True), data[..., ~b0s]], axis=-1
    ).astype(float)
    out = _fill_nonpositive(out, mask)
    bvals = np.r_[0, gtab.bvals[~b0s]]
    bvecs = np.vstack([[0, 0, 0], gtab.bvecs[~b0s]])
    new_gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=gtab.b0_threshold)

    signals = out[mask]
    if syn_b0 is None:
        mean_b0 = np.nanmean(signals[:, 0])
        lo, hi = np.round(0.1 * mean_b0), np.round(2 * mean_b0)
        step = max(1.0, np.round((hi - lo) / 200))
        syn_b0 = lo + step * np.arange(int(np.floor((hi - lo) / step)) + 1)
    syn_b0 = np.asarray(syn_b0, float)

    curves = _mk_curves(signals, design_matrix(new_gtab), syn_b0, n_threads=n_threads)
    flag, fixed = _detect(curves, signals[:, 0], syn_b0, threshold)
    out[mask, 0] = fixed
    flagged = np.zeros(mask.shape, bool)
    flagged[mask] = flag
    return out, new_gtab, flagged
