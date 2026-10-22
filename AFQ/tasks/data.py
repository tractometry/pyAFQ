import hashlib
import logging
import os
from pathlib import Path

import dipy.core.gradients as dpg
import dipy.reconst.dki as dpy_dki
import dipy.reconst.dti as dpy_dti
import dipy.reconst.fwdti as dpy_fwdti
import dipy.reconst.msdki as dpy_msdki
import immlib
import nibabel as nib
import numpy as np
from dipy.align import resample
from dipy.data import default_sphere, get_sphere
from dipy.io.gradients import read_bvals_bvecs
from dipy.reconst import shm
from dipy.reconst.dki_micro import axonal_water_fraction
from dipy.reconst.force import (
    FORCEModel,
    _get_force_cache_dir,
    compute_uncertainty_ambiguity,
)
from dipy.reconst.force_csd import force_informed_fodf, force_informed_fodf_ssst
from dipy.reconst.gqi import GeneralizedQSamplingModel
from dipy.reconst.rumba import RumbaSDModel
from dipy.reconst.weights_method import weights_method_wls_m_est
from dipy.sims.force import generate_force_simulations, save_force_simulations
from tqdm.auto import tqdm

import AFQ.api.bundle_dict as abd
import AFQ.data.fetch as afd
import AFQ.models.mkcurve as afq_mkcurve
import AFQ.models.msmt  # noqa: F401 (OSQP MSMT fit, used by force_informed_fodf)
from AFQ._fixes import gwi_odf
from AFQ.definitions.utils import Definition
from AFQ.models.asym_filtering import (
    compute_asymmetry_index,
    compute_odd_power_map,
    unified_filtering,
)
from AFQ.models.csd import CsdNanResponseError
from AFQ.models.csd import _fit as csd_fit_model
from AFQ.models.dti import _fit as dti_fit_model
from AFQ.models.dti import noise_from_b0
from AFQ.models.fwdti import _fit as fwdti_fit_model
from AFQ.models.QBallTP import anisotropic_index, anisotropic_power
from AFQ.tasks.decorators import as_file, as_fit_deriv, as_img
from AFQ.tasks.utils import with_name

logger = logging.getLogger("AFQ")


DIPY_GH = "https://github.com/dipy/dipy/blob/master/dipy/"


def _or_to_text(outlier_rejection_method):
    if outlier_rejection_method is True:
        return "RT"
    elif outlier_rejection_method is False:
        return "None"
    else:
        return str(outlier_rejection_method)


@immlib.calc("data", "gtab", "dwi", "dwi_affine")
def get_data_gtab(
    dwi_data_file,
    bval_file,
    bvec_file,
    min_bval=-np.inf,
    max_bval=np.inf,
    b0_threshold=50,
):
    """
    DWI data as an ndarray for selected b values,
    A DIPY GradientTable with all the gradient information,
    DWI data in a Nifti1Image,
    and the affine transformation of the DWI data

    Parameters
    ----------
    min_bval : float, optional
        Minimum b value you want to use
        from the dataset (other than b0), inclusive.
        If None, there is no minimum limit.
        Default: -np.inf
    max_bval : float, optional
        Maximum b value you want to use
        from the dataset (other than b0), inclusive.
        If None, there is no maximum limit.
        Default: np.inf
    b0_threshold : int, optional
        The value of b under which
        it is considered to be b0.
        Default: 50
    """
    img = nib.load(dwi_data_file)
    bvals, bvecs = read_bvals_bvecs(bval_file, bvec_file)

    data = img.get_fdata()
    valid_b = np.logical_or(
        np.logical_and(bvals >= min_bval, bvals <= max_bval), bvals <= b0_threshold
    )
    data = data[..., valid_b]
    bvals = bvals[valid_b]
    bvecs = bvecs[valid_b]

    gtab = dpg.gradient_table(bvals=bvals, bvecs=bvecs, b0_threshold=b0_threshold)
    img = nib.Nifti1Image(data, img.affine)
    return data, gtab, img, img.affine


@immlib.calc("b0")
@as_file("_b0ref.nii.gz")
@as_img
def b0(dwi, gtab):
    """
    full path to a nifti file containing the mean b0
    """
    mean_b0 = np.mean(dwi.get_fdata()[..., gtab.b0s_mask], -1)
    meta = dict(b0_threshold=gtab.b0_threshold)
    return mean_b0, meta


@immlib.calc("t1w_over_b0")
@as_file("_desc-T1wOverB0.nii.gz")
@as_img
def t1w_over_b0(structural_imap, b0, citations, min_b0_for_r1_approximation=1.05):
    """
    full path to a nifti file containing the T1w over mean b0
    which is a proxy for R1 [1]_

    Parameters
    ----------
    min_b0_for_r1_approximation : float, optional
        The minimum value of b0 to consider.
        Default: 1.05

    References
    ----------
    .. [1] Moskovich, S., Shtangel, O., & Mezer, A. (2024).
             Approximating R1 and R2: A quantitative approach to
             clinical weighted MRI. Hum. Brain Mapp., 45(18), e70102.

    """
    citations.add("Moskovich2024-qd")

    t1_img = nib.load(structural_imap["t1_masked"])
    b0_img = nib.load(b0)
    resampled_t1 = resample(t1_img, b0_img)
    data = np.zeros_like(resampled_t1.get_fdata(), dtype=float)
    data = np.divide(
        resampled_t1.get_fdata(),
        b0_img.get_fdata(),
        out=data,
        where=b0_img.get_fdata() >= min_b0_for_r1_approximation,
    )
    meta = dict(T1w=structural_imap["t1_masked"], b0=b0)
    return data, meta


@immlib.calc("t1w_over_log_b0")
@as_file("_desc-T1wOverLogB0.nii.gz")
@as_img
def t1w_over_log_b0(
    structural_imap, b0, citations, min_b0_for_logr1_approximation=1.05
):
    """
    full path to a nifti file containing the T1w over log(mean b0)
    which is a proxy for R1 [1]_

    Parameters
    ----------
    min_b0_for_logr1_approximation : float, optional
        The minimum value of b0 to consider.
        Default: 1.05

    References
    ----------
    .. [1] Moskovich, S., Shtangel, O., & Mezer, A. (2024).
             Approximating R1 and R2: A quantitative approach to
             clinical weighted MRI. Hum. Brain Mapp., 45(18), e70102.

    """
    citations.add("Moskovich2024-qd")

    t1_img = nib.load(structural_imap["t1_masked"])
    b0_img = nib.load(b0)
    resampled_t1 = resample(t1_img, b0_img)

    b0_data = b0_img.get_fdata()
    mask = b0_data >= min_b0_for_logr1_approximation

    log_b0 = np.full_like(b0_data, np.nan, dtype=float)
    np.log(b0_data, out=log_b0, where=mask)

    data = np.zeros_like(resampled_t1.get_fdata(), dtype=float)
    np.divide(
        resampled_t1.get_fdata(),
        log_b0,
        out=data,
        where=mask,
    )

    meta = dict(T1w=structural_imap["t1_masked"], b0=b0)
    return data, meta


@immlib.calc("masked_b0")
@as_file("_desc-masked_b0ref.nii.gz")
@as_img
def b0_mask(b0, brain_mask):
    """
    full path to a nifti file containing the
    mean b0 after applying the brain mask
    """
    img = nib.load(b0)
    brain_mask = nib.load(brain_mask).get_fdata().astype(bool)

    masked_data = img.get_fdata()
    masked_data[~brain_mask] = 0

    meta = dict(source=b0, masked=True)
    return masked_data, meta


@immlib.calc("dti_tf")
def dti_fit(dti_params, gtab):
    """DTI TensorFit object"""
    dti_params = nib.load(dti_params).get_fdata()
    tm = dpy_dti.TensorModel(gtab)
    evals, evecs = dpy_dti.decompose_tensor(dpy_dti.from_lower_triangular(dti_params))
    evecs = np.reshape(evecs, (evecs.shape[0], evecs.shape[1], evecs.shape[2], -1))
    return dpy_dti.TensorFit(tm, np.concatenate([evals, evecs], -1))


@immlib.calc("dti_params", "dti_s0")
@as_file(
    suffix=[
        "_model-tensor_param-diffusivity_dwimap.nii.gz",
        "_model-tensor_param-s0_dwimap.nii.gz",
    ],
    subfolder="models",
)
@as_img
def dti_params(
    brain_mask,
    data,
    gtab,
    bval_file,
    bvec_file,
    citations,
    b0_threshold=50,
    robust_tensor_fitting=False,
):
    """
    full path to a nifti file containing parameters
    for the DTI fit, s0 values of DTI fit

    Parameters
    ----------
    robust_tensor_fitting : bool, optional
        Whether to use robust_tensor_fitting when
        doing dti. Only applies to dti.
        Default: False
    b0_threshold : int, optional
        The value of b under which
        it is considered to be b0.
        Default: 50.
    """
    citations.add("basser1994mr")

    mask = nib.load(brain_mask).get_fdata()
    if robust_tensor_fitting:
        bvals, _ = read_bvals_bvecs(bval_file, bvec_file)
        sigma = noise_from_b0(data, gtab, bvals, mask=mask, b0_threshold=b0_threshold)
        fit_method = "RT"
    else:
        sigma = None
        fit_method = "WLS"
    dtf = dti_fit_model(gtab, data, mask=mask, sigma=sigma, return_S0_hat=True)
    meta = dict(
        Description="Diffusion Coefficient, encoded as a tensor representation",
        Units="mm^2/s",
        Model=dict(
            Parameters=dict(
                FitMethod=fit_method,
                OutlierRejectionMethod=_or_to_text(robust_tensor_fitting),
            ),
            ModelURL=f"{DIPY_GH}reconst/dti.py",
        ),
        OrientationEncoding=dict(
            EncodingAxis=3, Reference="ijk", TensorRank=2, Type="tensor"
        ),
    )
    meta_s0 = dict(
        Description="Estimated signal intensity with no diffusion weighting, ie. S0",
        Model=dict(
            Description="Diffusion Tensor",
            Parameters=dict(
                FitMethod=fit_method,
                OutlierRejectionMethod=_or_to_text(robust_tensor_fitting),
            ),
        ),
    )

    return [(dtf.lower_triangular(), meta), (dtf.model_S0, meta_s0)]


@immlib.calc("fwdti_tf")
def fwdti_fit(fwdti_params, gtab):
    """Free-water DTI TensorFit object"""
    fwdti_params = nib.load(fwdti_params).get_fdata()
    fwtm = dpy_fwdti.FreeWaterTensorModel(gtab)
    return dpy_fwdti.FreeWaterTensorFit(fwtm, fwdti_params)


@immlib.calc("fwdti_params")
@as_file(suffix="_model-fwtensor_param-diffusivity_dwimap.nii.gz", subfolder="models")
@as_img
def fwdti_params(brain_mask, data, gtab, citations):
    """
    Full path to a nifti file containing parameters
    for the free-water DTI fit.
    """
    citations.add("henriques2017re")

    mask = nib.load(brain_mask).get_fdata()
    dtf = fwdti_fit_model(data, gtab, mask=mask)
    meta = dict(
        Description=("Diffusion Coefficient, with free-water elimination"),
        Units="mm^2/s",
        Model=dict(
            Parameters=dict(FitMethod="NLS"),
            ModelURL=f"{DIPY_GH}reconst/fwdti.py",
        ),
        OrientationEncoding=dict(
            EncodingAxis=3, Reference="ijk", TensorRank=2, Type="tensor"
        ),
    )
    return dtf.model_params, meta


@immlib.calc("dki_tf")
def dki_fit(dki_params, gtab):
    """DKI DiffusionKurtosisFit object"""
    dki_params = nib.load(dki_params).get_fdata()
    tm = dpy_dki.DiffusionKurtosisModel(gtab)
    return dpy_dki.DiffusionKurtosisFit(tm, dki_params)


# NOTE: this is temporary and for testing
@immlib.calc("test_curve_params", "test_curve_fa", "test_curve_md", "test_curve_mkt")
@as_file(
    suffix=[
        "_model-curve_param-diffusivity_dwimap.nii.gz",
        "_model-curve_param-fa_dwimap.nii.gz",
        "_model-curve_param-md_dwimap.nii.gz",
        "_model-curve_param-mkt_dwimap.nii.gz",
    ],
    subfolder="models",
)
@as_img
def test_mkcurve(brain_mask, gtab, data, structural_imap, citations):
    """
    curve fit, curve fa, curve md, curve mkt
    """
    citations.add("henriques2021diffusional")

    dkimodel_kwargs = dict()
    fit_method = "wls"

    mask = nib.load(brain_mask).get_fdata()

    citations.add("zhang2019mk")
    data, gtab, _ = afq_mkcurve.mkcurve_correct(
        data, gtab, mask > 0, n_threads=structural_imap["n_threads"]
    )
    outlier_rejection_method = "MK-Curve"
    dkimodel = dpy_dki.DiffusionKurtosisModel(
        gtab,
        return_S0_hat=True,
        **dkimodel_kwargs,
    )
    dkf = dkimodel.fit(
        data,
        mask=mask > 0,
    )

    meta = dict(
        Description=(
            "Diffusion Coefficient, encoded as a kurtosis tensor representation"
        ),
        Units="mm^2/s",
        Model=dict(
            Parameters=dict(
                FitMethod=fit_method,
                OutlierRejectionMethod=outlier_rejection_method,
            ),
            ModelURL=f"{DIPY_GH}reconst/dki.py",
        ),
        OrientationEncoding=dict(
            EncodingAxis=3, Reference="ijk", TensorRank=4, Type="tensor"
        ),
    )

    return [(dkf.model_params, meta), (dkf.fa, meta), (dkf.md, meta), (dkf.mkt(), meta)]


@immlib.calc("dki_params", "dki_s0")
@as_file(
    suffix=[
        "_model-kurtosis_param-diffusivity_dwimap.nii.gz",
        "_model-kurtosis_param-s0_dwimap.nii.gz",
    ],
    subfolder="models",
)
@as_img
def dki_params(
    brain_mask,
    gtab,
    data,
    citations,
    structural_imap,
    use_robust=False,
    use_mkcurve=False,
):
    """
    full path to a nifti file containing
    parameters for the DKI fit, s0 values of DKI fit

    Parameters
    ----------
    use_robust : bool, optional
        Whether to use robust fitting when doing dki [1]_.
        Default: False
    use_mkcurve : bool, optional
        Whether to correct implausible voxels with MK-Curve [2]_
        before fitting DKI. Default: False

    References
    ----------
    .. [1] Coveney S, Afzali M, Mueller L, Teh I, Szczepankiewicz F,
           Jones DK, Schneider JE. Robust constrained weighted least squares
           for in vivo human cardiac diffusion kurtosis imaging.
           Magn Reson Med. 2026 Jan;95(1):220-233. doi: 10.1002/mrm.70037.
    .. [2] Zhang F, Ning L, O'Donnell LJ, Pasternak O. MK-curve -
           Characterizing the relation between mean kurtosis and alterations
           in the diffusion MRI signal. NeuroImage 196 (2019): 68-80.
    """
    citations.add("henriques2021diffusional")
    if use_robust:
        citations.add("Coveney2026-oa")
    if len(dpg.unique_bvals_magnitude(gtab.bvals)) < 3:
        raise ValueError(
            (
                "The DKI model requires at least 2 non-zero b-values, "
                f"but you provided {len(dpg.unique_bvals_magnitude(gtab.bvals))}"
                " b-values (including b=0)."
            )
        )
    if use_robust:
        dkimodel_kwargs = dict(weights_method=weights_method_wls_m_est, num_iter=6)
        fit_method = "rwls"
    else:
        dkimodel_kwargs = dict()
        fit_method = "wls"

    mask = nib.load(brain_mask).get_fdata()

    if use_mkcurve:
        citations.add("zhang2019mk")
        try:
            logger.info(
                Path(afq_mkcurve.__file__).with_name("LICENSE_MKCURVE.txt").read_text()
            )
        except OSError:
            logger.warning(
                "MK-Curve is used under license from The Brigham and Women's "
                "Hospital, Inc. (https://github.com/zhangfanmark/MK-Curve); "
                "the full license text, LICENSE_MKCURVE.txt, could not be read."
            )
        data, gtab, _ = afq_mkcurve.mkcurve_correct(
            data, gtab, mask > 0, n_threads=structural_imap["n_threads"]
        )
        outlier_rejection_method = "MK-Curve"
    else:
        outlier_rejection_method = _or_to_text(False)

    dkimodel = dpy_dki.DiffusionKurtosisModel(
        gtab,
        return_S0_hat=True,
        **dkimodel_kwargs,
    )
    dkf = dkimodel.fit(
        data,
        mask=mask > 0,
    )

    meta = dict(
        Description=(
            "Diffusion Coefficient, encoded as a kurtosis tensor representation"
        ),
        Units="mm^2/s",
        Model=dict(
            Parameters=dict(
                FitMethod=fit_method,
                OutlierRejectionMethod=outlier_rejection_method,
            ),
            ModelURL=f"{DIPY_GH}reconst/dki.py",
        ),
        OrientationEncoding=dict(
            EncodingAxis=3, Reference="ijk", TensorRank=4, Type="tensor"
        ),
    )

    meta_s0 = dict(
        Description="Estimated signal intensity with no diffusion weighting, ie. S0",
        Model=dict(
            Description="Diffusion Kurtosis Tensor",
            Parameters=dict(
                FitMethod="wls",
                OutlierRejectionMethod=_or_to_text(False),
            ),
        ),
    )

    return [(dkf.model_params, meta), (dkf.model_S0, meta_s0)]


@immlib.calc("msdki_tf")
def msdki_fit(msdki_params, gtab):
    """Mean Signal DKI DiffusionKurtosisFit object"""
    msdki_params = nib.load(msdki_params).get_fdata()
    tm = dpy_msdki.MeanDiffusionKurtosisModel(gtab)
    return dpy_msdki.MeanDiffusionKurtosisFit(tm, msdki_params)


@immlib.calc("msdki_params", "msdki_s0")
@as_file(
    suffix=[
        "_model-mskurtosis_param-diffusivity_dwimap.nii.gz",
        "_model-mskurtosis_param-s0_dwimap.nii.gz",
    ],
    subfolder="models",
)
@as_img
def msdki_params(brain_mask, gtab, data, citations):
    """
    full path to a nifti file containing
    parameters for the Mean Signal DKI fit,
    s0 values of Mean Signal DKI fit
    """
    citations.add("neto2018advanced")
    mask = nib.load(brain_mask).get_fdata()
    msdki_model = dpy_msdki.MeanDiffusionKurtosisModel(gtab, return_S0_hat=True)
    msdki_fit = msdki_model.fit(data, mask=mask)
    meta = dict(
        Description=(
            "Diffusion Coefficient, encoded as a kurtosis tensor representation"
        ),
        Units="mm^2/s",
        Model=dict(
            Description="Mean Signal Diffusion Kurtosis Tensor",
            Parameters=dict(FitMethod="wls", OutlierRejectionMethod=_or_to_text(False)),
            ModelURL=f"{DIPY_GH}reconst/msdki.py",
        ),
        OrientationEncoding=dict(
            EncodingAxis=3, Reference="ijk", TensorRank=4, Type="tensor"
        ),
    )

    meta_s0 = dict(
        Description="Estimated signal intensity with no diffusion weighting, ie. S0",
        Model=dict(
            Description="Mean Signal Diffusion Kurtosis Tensor",
            Parameters=dict(
                FitMethod="wls",
                OutlierRejectionMethod=_or_to_text(False),
            ),
        ),
    )

    return [(msdki_fit.model_params, meta), (msdki_fit.model_S0, meta_s0)]


@immlib.calc("msdki_msd")
@as_file("_model-mskurtosis_param-msd_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("MSDKI")
def msdki_msd(msdki_tf):
    """
    full path to a nifti file containing
    the MSDKI mean signal diffusivity
    """
    msd = msdki_tf.msd.copy()
    msd[msd < 0] = 0
    return msd, {"Description": "Mean Signal Diffusivity"}


@immlib.calc("msdki_msk")
@as_file("_model-mskurtosis_param-msk_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("MSDKI")
def msdki_msk(msdki_tf):
    """
    full path to a nifti file containing
    the MSDKI mean signal kurtosis
    """
    msk = msdki_tf.msk.copy()
    msk[msk < 0] = 0
    msk[msk > 10] = 0
    return msk, {"Description": "Mean Signal Kurtosis"}


@immlib.calc("csd_params")
@as_file(suffix="_model-csd_param-wm_dwimap.nii.gz", subfolder="models")
@as_img
def csd_params(
    dwi,
    brain_mask,
    gtab,
    data,
    citations,
    csd_response=None,
    csd_sh_order_max=None,
    csd_lambda_=1,
    csd_tau=0.1,
    csd_fa_thr=0.7,
):
    """
    full path to a nifti file containing
    parameters for the CSD fit

    Parameters
    ----------
    csd_response : tuple or None, optional.
        The response function to be used by CSD, as a tuple with two elements.
        The first is the eigen-values as an (3,) ndarray and the second is
        the signal value for the response function without diffusion-weighting
        (i.e. S0). If not provided, auto_response will be used to calculate
        these values.
        Default: None
    csd_sh_order_max : int or None, optional.
        If None, infer the number of parameters from the number of data
        volumes, but no larger than 8.
        Default: None
    csd_lambda_ : float, optional.
        weight given to the constrained-positivity regularization part of
        the deconvolution equation.
        Default: 1
    csd_tau : float, optional.
        threshold controlling the amplitude below which the corresponding
        fODF is assumed to be zero.  Ideally, tau should be set to
        zero. However, to improve the stability of the algorithm, tau is
        set to tau*100 percent of the mean fODF amplitude (here, 10 percent
        by default)
        (see [1]_).
        Default: 0.1
    csd_fa_thr : float, optional.
        The threshold on the FA used to calculate the single shell auto
        response. Can be useful to reduce for baby subjects.
        Default: 0.7

    References
    ----------
    .. [1] Tournier, J.D., et al. NeuroImage 2007. Robust determination of
            the fibre orientation distribution in diffusion MRI:
            Non-negativity constrained super-resolved spherical
            deconvolution
    """
    citations.add("tournier2007robust")
    mask = nib.load(brain_mask).get_fdata()
    try:
        csdm, csdf, sh_order_max = csd_fit_model(
            gtab,
            data,
            mask=mask,
            response=csd_response,
            sh_order_max=csd_sh_order_max,
            lambda_=csd_lambda_,
            tau=csd_tau,
            csd_fa_thr=csd_fa_thr,
        )
    except CsdNanResponseError as e:
        raise CsdNanResponseError(
            f"Could not compute CSD response function for file: {dwi}."
        ) from e

    meta_wm = dict(
        Model=dict(
            Description="Constrained Spherical Deconvolution (CSD)",
            URL="https://mrtrix.readthedocs.io/en/latest/constrained_spherical_deconvolution/constrained_spherical_deconvolution.html",
        ),
        Description="White matter",
        NonNegativity="constrained",
        OrientationEncoding=dict(
            EncodingAxis=3,
            Reference="xyz",
            SphericalHarmonicBasis="descoteaux",
            SphericalHarmonicDegree=sh_order_max,
            Type="sh",
        ),
        ResponseFunction=dict(
            Coefficients=csdm.response[0].tolist() + [csdm.response[1]], Type="eigen"
        ),
    )

    return csdf.shm_coeff, meta_wm


@immlib.calc("csd_aodf_params")
@as_file(suffix="_model-csd_param-aodf_dwimap.nii.gz", subfolder="models")
@as_img
def csd_aodf(structural_imap, csd_params, tracking_params, citations):
    """
    full path to a nifti file containing
    SSST CSD ODFs filtered by unified filtering [1]

    References
    ----------
    [1] Poirier and Descoteaux, 2024, "A Unified Filtering Method for
        Estimating Asymmetric Orientation Distribution Functions",
        Neuroimage, https://doi.org/10.1016/j.neuroimage.2024.120516
    """
    citations.add("poirier2024unified")
    citations.add("renauld2026tractography")
    sh_coeff = nib.load(csd_params).get_fdata()

    logger.info("Applying unified filtering to generate asymmetric CSD ODFs...")
    aodf = unified_filtering(
        sh_coeff,
        get_sphere(name=tracking_params["sphere"]),
        n_threads=structural_imap["n_threads"],
        low_mem=structural_imap["low_mem"],
    )

    return aodf, dict(
        Model=dict(
            Description=(
                "ODFs for Asymmetric Constrained Spherical Deconvolution (aCSD)"
            ),
            URL="https://doi.org/10.1016/j.neuroimage.2024.120516",
        ),
        Description="White matter",
        OrientationEncoding=dict(
            EncodingAxis=3,
            Reference="xyz",
            AntipodalSymmetry=False,
            Type="odf",
            Sphere=tracking_params["sphere"],
        ),
        Source=csd_params,
    )


@immlib.calc("csd_aodf_asi")
@as_file(suffix="_model-csd_param-asi_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("CSD_AODF")
def csd_aodf_asi(csd_aodf_params, brain_mask):
    """
    full path to a nifti file containing
    the CSD Asymmetric Index (ASI) [1]

    References
    ----------
    [1] S. Cetin Karayumak, E. Özarslan, and G. Unal,
        "Asymmetric Orientation Distribution Functions (AODFs)
        revealing intravoxel geometry in diffusion MRI"
        Magnetic Resonance Imaging, vol. 49, pp. 145-158, Jun. 2018,
        doi: https://doi.org/10.1016/j.mri.2018.03.006.
    """

    aodf = nib.load(csd_aodf_params).get_fdata()
    brain_mask = nib.load(brain_mask).get_fdata().astype(bool)
    asi = compute_asymmetry_index(aodf, brain_mask)

    return asi, {"Description": "Asymmetry Index"}


@immlib.calc("csd_aodf_opm")
@as_file(suffix="_model-csd_param-opm_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("CSD_AODF")
def csd_aodf_opm(csd_aodf_params, brain_mask):
    """
    full path to a nifti file containing
    the CSD odd-power map [1]

    References
    ----------
    [1] C. Poirier, E. St-Onge, and M. Descoteaux,
        "Investigating the Occurrence of Asymmetric Patterns in
        White Matter Fiber Orientation Distribution Functions"
        [Abstract], In: Proc. Intl. Soc. Mag. Reson. Med. 29 (2021),
        2021 May 15-20, Vancouver, BC, Abstract number 0865.
    """

    aodf = nib.load(csd_aodf_params).get_fdata()
    brain_mask = nib.load(brain_mask).get_fdata().astype(bool)
    opm = compute_odd_power_map(aodf, brain_mask)

    return opm, {"Description": "Odd Power Map"}


@immlib.calc("csd_pmap")
@as_file(suffix="_model-csd_param-apm_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("CSD")
def anisotropic_power_map(csd_params):
    """
    full path to a nifti file containing
    the anisotropic power map
    """
    sh_coeff = nib.load(csd_params).get_fdata()
    pmap = anisotropic_power(sh_coeff)
    return pmap, {"Description": "Anisotropic Power Map"}


@immlib.calc("csd_ai")
@as_file(suffix="_model-csd_param-ai_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("CSD")
def csd_anisotropic_index(csd_params):
    """
    full path to a nifti file containing
    the anisotropic index
    """
    sh_coeff = nib.load(csd_params).get_fdata()
    AI = anisotropic_index(sh_coeff)
    return AI, {"Description": "Anisotropic Index"}


@immlib.calc("gq_params", "gq_iso")
@as_file(
    suffix=[
        "_model-gq_param-odf_dwimap.nii.gz",
        "_model-gq_param-iso_dwimap.nii.gz",
    ],
    subfolder="models",
)
@as_img
def gq(gtab, data, tracking_params, citations, gq_sampling_length=1.2):
    """
    full path to a nifti file containing
    ODF for the Generalized Q-Sampling,
    full path to a nifti file containing isotropic diffusion component

    Parameters
    ----------
    gq_sampling_length : float
        Diffusion sampling length.
        Default: 1.2
    """
    citations.add("yeh2010generalized")
    gqmodel = GeneralizedQSamplingModel(gtab, sampling_length=gq_sampling_length)

    sphere = get_sphere(name=tracking_params["sphere"])

    odf = gwi_odf(gqmodel, data, sphere)

    odf_norm = odf / odf.max()
    ISO = odf_norm.min(axis=-1)
    GQ_meta = dict(
        Model=dict(
            Description="Generalized Q-Sampling Imaging Model",
            URL="https://dsi-studio.labsolver.org/ref/GQI.pdf",
        ),
        Parameters=dict(SamplingLength=gq_sampling_length),
    )

    odf_meta = GQ_meta.copy()
    odf_meta["Description"] = "ODF from Generalized Q-Sampling"
    iso_meta = GQ_meta.copy()
    iso_meta["Description"] = (
        "Isotropic Diffusion Component from Generalized Q-Sampling"
    )

    return [(odf, odf_meta), (ISO, iso_meta)]


@immlib.calc("rumba_params", "rumba_f_csf", "rumba_f_gm", "rumba_f_wm")
@as_file(
    suffix=[
        "_model-rumba_param-odf_dwimap.nii.gz",
        "_model-rumba_param-csf_probseg.nii.gz",
        "_model-rumba_param-gm_probseg.nii.gz",
        "_model-rumba_param-wm_probseg.nii.gz",
    ],
    subfolder="models",
)
@as_img
def rumba_params(
    gtab,
    data,
    brain_mask,
    tracking_params,
    citations,
    rumba_wm_response=None,
    rumba_gm_response=0.0008,
    rumba_csf_response=0.003,
    rumba_n_iter=600,
):
    """
    ODF for the RUMBA-SD model,
    full path to a nifti file containing
    the CSF volume fraction for each voxel,
    full path to a nifti file containing
    the GM volume fraction for each voxel,
    full path to a nifti file containing
    the white matter volume fraction for each voxel

    Parameters
    ----------
    rumba_wm_response: 1D or 2D ndarray or AxSymShResponse.
        Able to take response[0] from auto_response_ssst.
        default: array([0.0017, 0.0002, 0.0002])
    rumba_gm_response: float, optional
        Mean diffusivity for GM compartment.
        If None, then grey matter volume fraction is not computed.
        Default: 0.8e-3
    rumba_csf_response: float, optional
        Mean diffusivity for CSF compartment.
        If None, then CSF volume fraction is not computed.
        Default: 3.0e-3
    rumba_n_iter: int, optional
        Number of iterations for fODF estimation.
        Must be a positive int.
        Default: 600
    """
    citations.add("canales2015spherical")
    if rumba_wm_response is None:
        rumba_wm_response = np.asarray([0.0017, 0.0002, 0.0002])
    else:
        rumba_wm_response = np.asarray(rumba_wm_response)

    rumba_model = RumbaSDModel(
        gtab,
        wm_response=rumba_wm_response,
        gm_response=rumba_gm_response,
        csf_response=rumba_csf_response,
        n_iter=rumba_n_iter,
        recon_type="smf",
        n_coils=1,
        R=1,
        voxelwise=False,
        use_tv=False,
        sphere=get_sphere(tracking_params["sphere"]),
        verbose=True,
    )

    rumba_fit = rumba_model.fit(data, mask=nib.load(brain_mask).get_fdata())
    odf = rumba_fit.odf(sphere=get_sphere(name=tracking_params["sphere"]))

    model_meta = dict(
        Description=(
            "Robust and Unbiased Model-Based Spherical Deconvolution (RUMBA-SD)"
        ),
        URL="https://doi.org/10.1371/journal.pone.0138910",
    )
    odf_meta = dict(
        Model=model_meta,
        Description="ODF for the RUMBA-SD model",
        OrientationEncoding=dict(
            EncodingAxis=3,
            Reference="xyz",
            Type="odf",
            Sphere=tracking_params["sphere"],
        ),
        ResponseFunction=dict(Coefficients=rumba_wm_response.tolist(), Type="eigen"),
    )

    meta_wm = dict(
        Model=model_meta,
        Description="White matter volume fraction",
    )

    meta_gm = dict(
        Model=model_meta,
        Description="Gray matter volume fraction",
    )

    meta_csf = dict(
        Model=model_meta,
        Description="Cerebro-spinal fluid volume fraction",
    )

    return [
        (odf, odf_meta),
        (rumba_fit.f_csf, meta_csf),
        (rumba_fit.f_gm, meta_gm),
        (rumba_fit.f_wm, meta_wm),
    ]


@immlib.calc("opdt_params", "opdt_gfa")
@as_file(
    suffix=[
        "_model-opdt_param-wm_dwimap.nii.gz",
        "_model-opdt_param-gfa_dwimap.nii.gz",
    ],
    subfolder="models",
)
@as_img
def opdt_params(data, gtab, brain_mask, citations, opdt_sh_order_max=8):
    """
    full path to a nifti file containing
    parameters for the Orientation Probability Density Transform
    shm_coeff,
    full path to a nifti file containing GFA

    Parameters
    ----------
    opdt_sh_order_max : int
        Spherical harmonics order for OPDT model. Must be even.
        Default: 8
    """
    citations.add("tristan2009estimation")
    opdt_model = shm.OpdtModel(gtab, opdt_sh_order_max)
    opdt_fit = opdt_model.fit(data, mask=brain_mask)

    OPDT_meta = dict(
        Model=dict(
            Description="Orientation Probability Density Transform (OPDT)",
            URL="https://www.lpi.tel.uva.es/node/103",
        ),
        OrientationEncoding=dict(
            EncodingAxis=3,
            Reference="xyz",
            SphericalHarmonicBasis="descoteaux",
            SphericalHarmonicDegree=opdt_sh_order_max,
            Type="sh",
        ),
    )

    shm_meta = OPDT_meta.copy()
    shm_meta["Description"] = "White Matter"
    gfa_meta = OPDT_meta.copy()
    gfa_meta["Description"] = "Generalized Fractional Anisotropy"

    return [(opdt_fit._shm_coef, shm_meta), (opdt_fit.gfa, gfa_meta)]


@immlib.calc("opdt_pmap")
@as_file(suffix="_model-opdt_param-apm_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("OPDT")
def opdt_pmap(opdt_params):
    """
    full path to a nifti file containing
    the anisotropic power map from OPDT
    """
    sh_coeff = nib.load(opdt_params).get_fdata()
    pmap = anisotropic_power(sh_coeff)
    return pmap, {"Description": "Anisotropic Power Map"}


@immlib.calc("opdt_ai")
@as_file(suffix="_model-opdt_param-ai_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("OPDT")
def opdt_ai(opdt_params):
    """
    full path to a nifti file containing
    the anisotropic index from OPDT
    """
    sh_coeff = nib.load(opdt_params).get_fdata()
    AI = anisotropic_index(sh_coeff)
    return AI, {"Description": "Anisotropic Index"}


@immlib.calc("csa_params", "csa_gfa")
@as_file(
    suffix=["_model-csa_param-wm_dwimap.nii.gz", "_model-csa_param-gfa_dwimap.nii.gz"],
    subfolder="models",
)
@as_img
def csa_params(data, gtab, brain_mask, citations, csa_sh_order_max=8):
    """
    full path to a nifti file containing
    parameters for the Constant Solid Angle
    shm_coeff,
    full path to a nifti file containing GFA

    Parameters
    ----------
    csa_sh_order_max : int
        Spherical harmonics order for CSA model. Must be even.
        Default: 8
    """
    citations.add("aganj2010reconstruction")
    csa_model = shm.CsaOdfModel(gtab, csa_sh_order_max)
    csa_fit = csa_model.fit(data, mask=brain_mask)

    CSA_meta = dict(
        Model=dict(
            Description="Constant Solid Angle (CSA)",
            URL="https://doi.org/10.1016/j.neuroimage.2009.04.049",
        ),
        OrientationEncoding=dict(
            EncodingAxis=3,
            Reference="xyz",
            SphericalHarmonicBasis="descoteaux",
            SphericalHarmonicDegree=csa_sh_order_max,
            Type="sh",
        ),
    )

    shm_meta = CSA_meta.copy()
    shm_meta["Description"] = "White Matter"
    gfa_meta = CSA_meta.copy()
    gfa_meta["Description"] = "Generalized Fractional Anisotropy"

    return [(csa_fit._shm_coef, shm_meta), (csa_fit.gfa, gfa_meta)]


@immlib.calc("csa_pmap")
@as_file(suffix="_model-csa_param-apm_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("CSA")
def csa_pmap(csa_params):
    """
    full path to a nifti file containing
    the anisotropic power map from CSA
    """
    sh_coeff = nib.load(csa_params).get_fdata()
    pmap = anisotropic_power(sh_coeff)
    return pmap, {"Description": "Anisotropic Power Map"}


@immlib.calc("csa_ai")
@as_file(suffix="_model-csa_param-ai_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("CSA")
def csa_ai(csa_params):
    """
    full path to a nifti file containing
    the anisotropic index from CSA
    """
    sh_coeff = nib.load(csa_params).get_fdata()
    AI = anisotropic_index(sh_coeff)
    return AI, {"Description": "Anisotropic Index"}


@immlib.calc("fwdti_fa")
@as_file(suffix="_model-fwtensor_param-fa_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("FWDTI")
def fwdti_fa(fwdti_tf):
    """
    full path to a nifti file containing the Free-water DTI fractional
    anisotropy
    """
    return fwdti_tf.fa, {"Description": "Free Water Fractional Anisotropy"}


@immlib.calc("fwdti_md")
@as_file(suffix="_model-fwtensor_param-md_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("FWDTI")
def fwdti_md(fwdti_tf):
    """
    full path to a nifti file containing the Free-water DTI mean diffusivity
    """
    return fwdti_tf.md, {"Description": "Free Water Mean Diffusivity"}


@immlib.calc("fwdti_fwf")
@as_file(suffix="_model-fwtensor_param-fwf_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("FWDTI")
def fwdti_fwf(fwdti_tf):
    """
    full path to a nifti file containing the Free-water DTI free water fraction
    """
    return fwdti_tf.f, {"Description": "Free Water Fraction"}


@immlib.calc("dti_fa")
@as_file(suffix="_model-tensor_param-fa_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DTI")
def dti_fa(dti_tf):
    """
    full path to a nifti file containing
    the DTI fractional anisotropy
    """
    return dti_tf.fa, {"Description": "Fractional Anisotropy"}


@immlib.calc("dti_lt0", "dti_lt1", "dti_lt2", "dti_lt3", "dti_lt4", "dti_lt5")
def dti_lt(dti_tf, dwi_affine):
    """
    Image of first element in the DTI tensor according to DIPY convention
    i.e. Dxx (rate of diffusion from the left to right side of the brain),
    Image of second element in the DTI tensor according to DIPY convention
    i.e. Dyy (rate of diffusion from the posterior to anterior part of
    the brain),
    Image of third element in the DTI tensor according to DIPY convention
    i.e. Dzz (rate of diffusion from the inferior to superior part of the
    brain),
    Image of fourth element in the DTI tensor according to DIPY convention
    i.e. Dxy (rate of diffusion in the xy plane indicating the
    relationship between the x and y directions),
    Image of fifth element in the DTI tensor according to DIPY convention
    i.e. Dxz (rate of diffusion in the xz plane indicating the
    relationship between the x and z directions),
    Image of sixth element in the DTI tensor according to DIPY convention
    i.e. Dyz (rate of diffusion in the yz plane indicating the
    relationship between the y and z directions)
    """
    dti_lt_dict = {}
    for ii in range(6):
        dti_lt_dict[f"dti_lt{ii}"] = nib.Nifti1Image(
            dti_tf.lower_triangular()[..., ii], dwi_affine
        )
    return dti_lt_dict


@immlib.calc("dti_cfa")
@as_file(suffix="_model-tensor_param-cfa_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DTI")
def dti_cfa(dti_tf):
    """
    full path to a nifti file containing
    the DTI color fractional anisotropy
    """
    return dti_tf.color_fa, {"Description": "Color Fractional Anisotropy"}


@immlib.calc("dti_pdd")
@as_file(suffix="_model-tensor_param-pdd_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DTI")
def dti_pdd(dti_tf):
    """
    full path to a nifti file containing
    the DTI principal diffusion direction
    """
    pdd = dti_tf.directions.squeeze()
    # Invert the x coordinates:
    pdd[..., 0] = pdd[..., 0] * -1
    return pdd, {"Description": "Principal Diffusion Direction"}


@immlib.calc("dti_md")
@as_file("_model-tensor_param-md_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DTI")
def dti_md(dti_tf):
    """
    full path to a nifti file containing
    the DTI mean diffusivity
    """
    return dti_tf.md, {"Description": "Mean Diffusivity"}


@immlib.calc("dti_ga")
@as_file(suffix="_model-tensor_param-ga_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DTI")
def dti_ga(dti_tf):
    """
    full path to a nifti file containing
    the DTI geodesic anisotropy
    """
    return dti_tf.ga, {"Description": "Geodesic Anisotropy"}


@immlib.calc("dti_rd")
@as_file(suffix="_model-tensor_param-rd_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DTI")
def dti_rd(dti_tf):
    """
    full path to a nifti file containing
    the DTI radial diffusivity
    """
    return dti_tf.rd, {"Description": "Radial Diffusivity"}


@immlib.calc("dti_ad")
@as_file(suffix="_model-tensor_param-ad_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DTI")
def dti_ad(dti_tf):
    """
    full path to a nifti file containing
    the DTI axial diffusivity
    """
    return dti_tf.ad, {"Description": "Axial Diffusivity"}


@immlib.calc(
    "dki_kt0",
    "dki_kt1",
    "dki_kt2",
    "dki_kt3",
    "dki_kt4",
    "dki_kt5",
    "dki_kt6",
    "dki_kt7",
    "dki_kt8",
    "dki_kt9",
    "dki_kt10",
    "dki_kt11",
    "dki_kt12",
    "dki_kt13",
    "dki_kt14",
)
def dki_kt(dki_tf, dwi_affine):
    """
    Image of first element in the DKI kurtosis model,
    Image of second element in the DKI kurtosis model,
    Image of third element in the DKI kurtosis model,
    Image of fourth element in the DKI kurtosis model,
    Image of fifth element in the DKI kurtosis model,
    Image of sixth element in the DKI kurtosis model,
    Image of seventh element in the DKI kurtosis model,
    Image of eighth element in the DKI kurtosis model,
    Image of ninth element in the DKI kurtosis model,
    Image of tenth element in the DKI kurtosis model,
    Image of eleventh element in the DKI kurtosis model,
    Image of twelfth element in the DKI kurtosis model,
    Image of thirteenth element in the DKI kurtosis model,
    Image of fourteenth element in the DKI kurtosis model,
    Image of fifteenth element in the DKI kurtosis model
    """
    dki_kt_dict = {}
    for ii in range(15):
        dki_kt_dict[f"dki_kt{ii}"] = nib.Nifti1Image(dki_tf.kt[..., ii], dwi_affine)
    return dki_kt_dict


@immlib.calc("dki_lt0", "dki_lt1", "dki_lt2", "dki_lt3", "dki_lt4", "dki_lt5")
def dki_lt(dki_tf, dwi_affine):
    """
    Image of first element in the DTI tensor from DKI,
    Image of second element in the DTI tensor from DKI,
    Image of third element in the DTI tensor from DKI,
    Image of fourth element in the DTI tensor from DKI,
    Image of fifth element in the DTI tensor from DKI,
    Image of sixth element in the DTI tensor from DKI
    """
    dki_lt_dict = {}
    for ii in range(6):
        dki_lt_dict[f"dki_lt{ii}"] = nib.Nifti1Image(
            dki_tf.lower_triangular()[..., ii], dwi_affine
        )
    return dki_lt_dict


@immlib.calc("dki_cfa")
@as_file(suffix="_model-kurtosis_param-cfa_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DKI")
def dki_cfa(dki_tf):
    """
    full path to a nifti file containing
    the DKI color fractional anisotropy
    """
    return dki_tf.color_fa, {"Description": "Color Fractional Anisotropy"}


@immlib.calc("dki_fa")
@as_file("_model-kurtosis_param-fa_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DKI")
def dki_fa(dki_tf):
    """
    full path to a nifti file containing
    the DKI fractional anisotropy
    """
    return dki_tf.fa, {"Description": "Fractional Anisotropy"}


@immlib.calc("dki_md")
@as_file("_model-kurtosis_param-md_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DKI")
def dki_md(dki_tf):
    """
    full path to a nifti file containing
    the DKI mean diffusivity
    """
    return dki_tf.md, {"Description": "Mean Diffusivity"}


@immlib.calc("dki_awf")
@as_file("_model-kurtosis_param-awf_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DKI")
def dki_awf(dki_params, tracking_params, gtol=1e-2):
    """
    full path to a nifti file containing
    the DKI axonal water fraction

    Parameters
    ----------
    gtol : float, optional
        This input is to refine kurtosis maxima under the precision of
        the directions sampled on the sphere class instance.
        The gradient of the convergence procedure must be less than gtol
        before successful termination.
        If gtol is None, fiber direction is directly taken from the initial
        sampled directions of the given sphere object.
        Default: 1e-2
    """
    dki_params = nib.load(dki_params).get_fdata()
    return axonal_water_fraction(
        dki_params, sphere=tracking_params["sphere"], gtol=gtol
    ), {"Description": "Axonal Water Fraction"}


@immlib.calc("dki_mk")
@as_file("_model-kurtosis_param-mk_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DKI")
def dki_mk(dki_tf):
    """
    full path to a nifti file containing
    the DKI mean kurtosis file
    """
    return dki_tf.mk(), {"Description": "Mean Kurtosis"}


@immlib.calc("dki_mkt")
@as_file("_model-kurtosis_param-mkt_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DKI")
def dki_mkt(dki_tf):
    """
    full path to a nifti file containing
    the DKI mean kurtosis tensor file
    """
    return dki_tf.mkt(), {"Description": "Mean Kurtosis Tensor"}


@immlib.calc("dki_kfa")
@as_file("_model-kurtosis_param-kfa_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DKI")
def dki_kfa(dki_tf):
    """
    full path to a nifti file containing
    the DKI kurtosis FA file

    References
    ----------
    .. [Hansen2019] Hansen B. An Introduction to Kurtosis Fractional
    Anisotropy. AJNR Am J Neuroradiol. 2019 Oct;40(10):1638-1641.
    doi: 10.3174/ajnr.A6235. Epub 2019 Sep 26. PMID: 31558496;
    PMCID: PMC7028548.
    """
    return dki_tf.kfa, {"Description": "Kurtosis Fractional Anisotropy"}


@immlib.calc("dki_cl")
@as_file("_model-kurtosis_param-cl_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DKI")
def dki_cl(dki_tf):
    """
    full path to a nifti file containing
    the DKI linearity file
    """
    return dki_tf.linearity, {"Description": "Linearity"}


@immlib.calc("dki_cp")
@as_file("_model-kurtosis_param-cp_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DKI")
def dki_cp(dki_tf):
    """
    full path to a nifti file containing
    the DKI planarity file
    """
    return dki_tf.planarity, {"Description": "Planarity"}


@immlib.calc("dki_cs")
@as_file("_model-kurtosis_param-cs_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DKI")
def dki_cs(dki_tf):
    """
    full path to a nifti file containing
    the DKI sphericity file
    """
    return dki_tf.sphericity, {"Description": "Sphericity"}


@immlib.calc("dki_ga")
@as_file(suffix="_model-kurtosis_param-ga_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DKI")
def dki_ga(dki_tf):
    """
    full path to a nifti file containing
    the DKI geodesic anisotropy
    """
    return dki_tf.ga, {"Description": "Geodesic Anisotropy"}


@immlib.calc("dki_rd")
@as_file(suffix="_model-kurtosis_param-rd_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DKI")
def dki_rd(dki_tf):
    """
    full path to a nifti file containing
    the DKI radial diffusivity
    """
    return dki_tf.rd, {"Description": "Radial Diffusivity"}


@immlib.calc("dki_ad")
@as_file(suffix="_model-kurtosis_param-ad_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DKI")
def dki_ad(dki_tf):
    """
    full path to a nifti file containing
    the DKI axial diffusivity
    """
    return dki_tf.ad, {"Description": "Axial Diffusivity"}


@immlib.calc("dki_rk")
@as_file(suffix="_model-kurtosis_param-rk_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DKI")
def dki_rk(dki_tf):
    """
    full path to a nifti file containing
    the DKI radial kurtosis
    """
    return dki_tf.rk(), {"Description": "Radial Kurtosis"}


@immlib.calc("dki_ak")
@as_file(suffix="_model-kurtosis_param-ak_dwimap.nii.gz", subfolder="models")
@as_fit_deriv("DKI")
def dki_ak(dki_tf):
    """
    full path to a nifti file containing
    the DKI axial kurtosis file
    """
    return dki_tf.ak(), {"Description": "Axial Kurtosis"}


_FORCE_OUTPUTS = [
    ("fa", "fa_dwimap"),
    ("md", "md_dwimap"),
    ("rd", "rd_dwimap"),
    ("wm_fraction", "wm_probseg"),
    ("gm_fraction", "gm_probseg"),
    ("csf_fraction", "csf_probseg"),
    ("num_fibers", "nfibers_dwimap"),
    ("dispersion", "odi_dwimap"),
    ("nd", "nd_dwimap"),
    ("ufa_wm", "ufawm_dwimap"),
    ("ufa_voxel", "ufa_dwimap"),
    ("uncertainty", "uncertainty_dwimap"),
    ("ambiguity", "ambiguity_dwimap"),
    ("odf_params", "odf_dwimap"),
    ("rtop", "rtop_dwimap"),
    ("rtap", "rtap_dwimap"),
    ("rtpp", "rtpp_dwimap"),
    ("msd", "msd_dwimap"),
    ("qiv", "qiv_dwimap"),
    ("micro_fa", "qtiufa_dwimap"),
    ("coherence", "coherence_dwimap"),
    ("k_bulk", "kbulk_dwimap"),
    ("k_shear", "kshear_dwimap"),
    ("rnt", "rnt_dwimap"),
    ("rn0", "rn0_dwimap"),
    ("rnd", "rnd_dwimap"),
    ("hnt", "hnt_dwimap"),
    ("hn0", "hn0_dwimap"),
    ("hnd", "hnd_dwimap"),
    ("fnt", "fnt_dwimap"),
    ("gfa", "gfa_dwimap"),
    ("qa", "qa_dwimap"),
    ("ak", "ak_dwimap"),
    ("rk", "rk_dwimap"),
    ("mk", "mk_dwimap"),
    ("mkt", "mkt_dwimap"),
    ("kfa", "kfa_dwimap"),
    ("kernel", "kernel_dwimap"),
]

# volumes of the force_kernel output, in the order force_informed_fodf expects
_FORCE_KERNEL = (
    "WM axial diffusivity",
    "WM extra-axonal radial diffusivity",
    "WM intra-axonal fraction",
    "CSF diffusivity",
    "GM diffusivity",
)


def _load_force_library(model, gtab, force_num_simulations, n_threads):
    """
    Generate (or load from cache) the FORCE library into `model`.

    Uses dipy.sims.force directly because FORCEModel.generate does not
    expose store_mixture, which the FORCE-informed fODF kernels need.
    The cache key includes everything that changes the library, unlike
    DIPY's own FORCE cache, which ignores the compute flags.
    """
    key = hashlib.sha1()
    key.update(b"afq-force-v1:dki,mapmri,qti,rsi,gqi,mixture,canonical")
    key.update(str(int(force_num_simulations)).encode())
    key.update((np.round(gtab.bvals) + 0.0).tobytes())
    key.update((np.round(gtab.bvecs, 4) + 0.0).tobytes())
    path = Path(_get_force_cache_dir()) / f"afq_force_{key.hexdigest()[:16]}.npz"
    if not path.exists():
        sims = generate_force_simulations(
            gtab,
            num_simulations=force_num_simulations,
            num_cpus=n_threads,
            compute_dki=True,
            compute_mapmri=True,
            compute_qti=True,
            compute_rsi=True,
            compute_gqi=True,
            metric_method="canonical",
            store_mixture=True,
            verbose=True,
        )
        # write then rename, so a parallel subject never reads a partial file
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        save_force_simulations(sims, str(tmp))
        os.replace(tmp, path)
        del sims
    logger.info(f"Loading FORCE library from {path}")
    model.load(str(path))
    # per-entry mixture ODFs are large and not needed for matching
    for k in ("intra_odf", "extra_odf"):
        model.simulations.pop(k, None)


def _force_outputs(
    gtab,
    data,
    mask,
    n_threads,
    force_num_simulations,
    force_n_neighbors,
    force_sh_order_max,
):
    """
    Fit FORCE and return its outputs in _FORCE_OUTPUTS order.

    Matches in chunks and writes each chunk straight into float32 volumes,
    instead of using FORCEModel.fit, which keeps every chunk's results,
    builds one Python object per voxel and computes per-parameter
    uncertainty maps that are not saved here.
    """
    model = FORCEModel(gtab, n_neighbors=force_n_neighbors, use_posterior=False)
    _load_force_library(model, gtab, force_num_simulations, n_threads)
    sims = model.simulations
    _, inv_b = shm.sh_to_sf_matrix(default_sphere, sh_order_max=force_sh_order_max)
    extra_dims = {"odf_params": (inv_b.shape[1],), "kernel": (len(_FORCE_KERNEL),)}
    vols = {
        name: np.zeros(mask.shape + extra_dims.get(name, ()), dtype=np.float32)
        for name, _ in _FORCE_OUTPUTS
    }
    vox = np.argwhere(mask)
    chunk_size = 10_000
    for start in tqdm(range(0, len(vox), chunk_size), desc="FORCE matching"):
        idx = tuple(vox[start : start + chunk_size].T)
        chunk = np.asarray(data[idx], dtype=np.float32)
        norms = np.linalg.norm(chunk, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        sim, nbrs = model._index.search(chunk / norms, k=model.n_neighbors)
        scores = sim - model._penalty_array[nbrs]
        lib_idx = nbrs[np.arange(len(nbrs)), np.argmax(scores, axis=1)]

        unc, amb = compute_uncertainty_ambiguity(scores)
        vols["uncertainty"][idx] = unc
        vols["ambiguity"][idx] = amb
        for name, _ in _FORCE_OUTPUTS:
            if name in sims:
                vols[name][idx] = sims[name][lib_idx]

        # nd = wm_fraction * intra-axonal fraction (GM contributes no nd)
        wm_frac = sims["wm_fraction"][lib_idx]
        f_intra = np.divide(
            sims["nd"][lib_idx], wm_frac, out=np.zeros_like(wm_frac), where=wm_frac > 0
        )
        vols["kernel"][idx] = np.stack(
            [
                sims["wm_d_par"][lib_idx],
                sims["wm_d_perp"][lib_idx],
                f_intra,
                sims["csf_d"][lib_idx],
                sims["gm_d"][lib_idx],
            ],
            axis=-1,
        )

        # same ODF scaling as dipy's force_peaks
        odf = sims["odfs"][lib_idx].astype(np.float32)
        v_max = odf.max(axis=1, keepdims=True)
        v_min = odf.min(axis=1, keepdims=True)
        odf = np.where(v_max > 1.0, (odf - v_min) / (v_max - v_min + 1e-12), odf)
        vols["odf_params"][idx] = odf @ inv_b

    model_meta = dict(
        Description="FORCE (best match, no posterior)",
        Parameters=dict(
            NumSimulations=force_num_simulations,
            NNeighbors=force_n_neighbors,
            MetricMethod="canonical",
        ),
        ModelURL=f"{DIPY_GH}reconst/force.py",
    )

    def meta(description, **extra):
        return dict(Model=model_meta, Description=description, **extra)

    return [
        (vols["fa"], meta("Fractional anisotropy")),
        (vols["md"], meta("Mean diffusivity", Units="mm^2/s")),
        (vols["rd"], meta("Radial diffusivity", Units="mm^2/s")),
        (vols["wm_fraction"], meta("White matter volume fraction")),
        (vols["gm_fraction"], meta("Gray matter volume fraction")),
        (vols["csf_fraction"], meta("Cerebro-spinal fluid volume fraction")),
        (vols["num_fibers"], meta("Number of fiber populations")),
        (vols["dispersion"], meta("Orientation dispersion index")),
        (vols["nd"], meta("Neurite density")),
        (vols["ufa_wm"], meta("Microscopic FA, white matter compartment")),
        (vols["ufa_voxel"], meta("Microscopic FA, voxel average")),
        (vols["uncertainty"], meta("IQR of penalized match scores")),
        (vols["ambiguity"], meta("Fraction of neighbors above half-max score")),
        (
            vols["odf_params"],
            meta(
                "FORCE ODF",
                OrientationEncoding=dict(
                    EncodingAxis=3,
                    Reference="xyz",
                    Type="sh",
                    SphericalHarmonicBasis="descoteaux07",
                    SphericalHarmonicDegree=force_sh_order_max,
                ),
            ),
        ),
        (vols["rtop"], meta("Return-to-origin probability (MAP-MRI, closed form)")),
        (vols["rtap"], meta("Return-to-axis probability (MAP-MRI, closed form)")),
        (vols["rtpp"], meta("Return-to-plane probability (MAP-MRI, closed form)")),
        (vols["msd"], meta("Mean squared displacement (MAP-MRI, closed form)")),
        (vols["qiv"], meta("Q-space inverse variance (MAP-MRI, closed form)")),
        (vols["micro_fa"], meta("Microscopic FA (QTI, closed form)")),
        (vols["coherence"], meta("Microscopic orientation coherence (QTI)")),
        (vols["k_bulk"], meta("Isotropic (bulk) kurtosis (QTI)")),
        (vols["k_shear"], meta("Anisotropic (shear) kurtosis (QTI)")),
        (vols["rnt"], meta("RSI restricted total")),
        (vols["rn0"], meta("RSI restricted isotropic")),
        (vols["rnd"], meta("RSI restricted directional")),
        (vols["hnt"], meta("RSI hindered total")),
        (vols["hn0"], meta("RSI hindered isotropic")),
        (vols["hnd"], meta("RSI hindered directional")),
        (vols["fnt"], meta("RSI free-water total")),
        (vols["gfa"], meta("Generalized fractional anisotropy (GQI, mixture ODF)")),
        (vols["qa"], meta("Quantitative anisotropy (GQI, mixture ODF)")),
        (vols["ak"], meta("Axial kurtosis (DKI)")),
        (vols["rk"], meta("Radial kurtosis (DKI)")),
        (vols["mk"], meta("Mean kurtosis (DKI)")),
        (vols["mkt"], meta("Mean kurtosis tensor (DKI)")),
        (vols["kfa"], meta("Kurtosis fractional anisotropy (DKI)")),
        (
            vols["kernel"],
            meta(
                "Per-voxel FORCE response kernel, one volume each: "
                + "; ".join(_FORCE_KERNEL),
                Units="mm^2/s for diffusivities",
            ),
        ),
    ]


@immlib.calc(*[f"force_{name}" for name, _ in _FORCE_OUTPUTS])
@as_file(
    suffix=[f"_model-force_param-{suffix}.nii.gz" for _, suffix in _FORCE_OUTPUTS],
    subfolder="models",
)
@as_img
def force_params(
    gtab,
    data,
    brain_mask,
    citations,
    structural_imap,
    force_num_simulations=500000,
    force_n_neighbors=50,
    force_sh_order_max=8,
):
    """
    full paths to nifti files containing the FORCE
    FA, MD, RD, WM fraction, GM fraction, CSF fraction,
    number of fibers, dispersion, neurite density, microFA WM,
    microFA voxel, match uncertainty, match ambiguity,
    the ODF as SH coefficients,
    MAP-MRI RTOP, MAP-MRI RTAP, MAP-MRI RTPP, MAP-MRI MSD, MAP-MRI QIV,
    QTI microFA, QTI coherence, QTI bulk kurtosis, QTI shear kurtosis,
    RSI restricted total, RSI restricted isotropic,
    RSI restricted directional, RSI hindered total,
    RSI hindered isotropic, RSI hindered directional,
    RSI free-water total, GQI GFA, GQI QA,
    DKI AK, DKI RK, DKI MK, DKI MKT, DKI KFA,
    and the FORCE response kernel

    Parameters
    ----------
    force_num_simulations : int, optional
        Number of simulated voxels in the FORCE library. The library is
        cached in ${DIPY_FORCE_CACHE_DIR}, or else
        ${DIPY_HOME}/force_simulations, and reused across subjects
        with the same gradient table.
        Default: 500000
    force_n_neighbors : int, optional
        Number of nearest library entries considered per voxel.
        Default: 50
    force_sh_order_max : int, optional
        Maximum spherical harmonic order for the FORCE ODF.
        Default: 8
    """
    citations.add("Shah2026")
    return _force_outputs(
        gtab,
        data,
        nib.load(brain_mask).get_fdata() > 0,
        structural_imap["n_threads"],
        force_num_simulations,
        force_n_neighbors,
        force_sh_order_max,
    )


def _force_fodf_inputs(gtab, data, brain_mask, kernel_file):
    """S0-normalized in-mask signals and kernels for FORCE-informed CSD."""
    mask = nib.load(brain_mask).get_fdata() > 0
    s0 = data[..., gtab.b0s_mask].mean(-1)
    keep = mask & (s0 > 0)
    # the FORCE responses use S0 = 1
    signals = data[keep] / s0[keep, None]
    kernel = nib.load(kernel_file).get_fdata()[keep]
    return keep, signals, kernel


def _force_fodf_meta(description, kernel_file, sh_order_max):
    return dict(
        Model=dict(
            Description=description,
            ModelURL=f"{DIPY_GH}reconst/force_csd.py",
        ),
        Description="White matter fODF",
        OrientationEncoding=dict(
            EncodingAxis=3,
            Reference="xyz",
            Type="sh",
            SphericalHarmonicBasis="descoteaux07",
            SphericalHarmonicDegree=sh_order_max,
        ),
        Source=kernel_file,
    )


@immlib.calc("force_msmt_fodf_params")
@as_file(suffix="_model-force_param-msmtfodf_dwimap.nii.gz", subfolder="models")
@as_img
def force_msmt_fodf(
    gtab, data, brain_mask, force_kernel, citations, force_sh_order_max=8
):
    """
    full path to a nifti file containing the FORCE-informed
    multi-shell multi-tissue CSD fODF
    """
    citations.add("Shah2026")
    shells = dpg.unique_bvals_tolerance(gtab.bvals, tol=50)
    if np.sum(shells > gtab.b0_threshold) < 2:
        raise ValueError(
            "FORCE-informed MSMT CSD needs at least 2 non-zero b-value shells; "
            "use force_ssst_fodf for single-shell data."
        )
    keep, signals, kernel = _force_fodf_inputs(gtab, data, brain_mask, force_kernel)
    sh, _ = force_informed_fodf(signals, gtab, kernel, sh_order_max=force_sh_order_max)
    fodf = np.zeros(keep.shape + (sh.shape[-1],), dtype=np.float32)
    fodf[keep] = sh
    return fodf, _force_fodf_meta(
        "FORCE-informed multi-shell multi-tissue CSD, "
        "with per-voxel FORCE response kernels",
        force_kernel,
        force_sh_order_max,
    )


@immlib.calc("force_ssst_fodf_params")
@as_file(suffix="_model-force_param-ssstfodf_dwimap.nii.gz", subfolder="models")
@as_img
def force_ssst_fodf(
    gtab, data, brain_mask, force_kernel, citations, force_sh_order_max=8
):
    """
    full path to a nifti file containing the FORCE-informed
    single-shell CSD fODF, fit to the b0s and the lowest shell
    """
    citations.add("Shah2026")
    keep, signals, kernel = _force_fodf_inputs(gtab, data, brain_mask, force_kernel)
    # force_informed_fodf_ssst builds its response at the lowest shell,
    # so only fit those volumes (and the b0s) on multi-shell data
    shells = dpg.unique_bvals_tolerance(gtab.bvals, tol=50)
    shell = shells[shells > gtab.b0_threshold][0]
    sel = gtab.b0s_mask | (np.abs(gtab.bvals - shell) <= 50)
    shell_gtab = dpg.gradient_table(
        gtab.bvals[sel], bvecs=gtab.bvecs[sel], b0_threshold=gtab.b0_threshold
    )
    sh, _ = force_informed_fodf_ssst(
        signals[:, sel], shell_gtab, kernel, sh_order_max=force_sh_order_max
    )
    fodf = np.zeros(keep.shape + (sh.shape[-1],), dtype=np.float32)
    fodf[keep] = sh
    return fodf, _force_fodf_meta(
        f"FORCE-informed single-shell CSD at b={shell:.0f}, "
        "with per-voxel FORCE response kernels",
        force_kernel,
        force_sh_order_max,
    )


@immlib.calc("force_ssst_aodf_params")
@as_file(suffix="_model-force_param-ssstaodf_dwimap.nii.gz", subfolder="models")
@as_img
def force_ssst_aodf(
    structural_imap, force_ssst_fodf_params, tracking_params, citations
):
    """
    full path to a nifti file containing
    FORCE-informed SSST CSD fODFs filtered by unified filtering [1]

    References
    ----------
    [1] Poirier and Descoteaux, 2024, "A Unified Filtering Method for
        Estimating Asymmetric Orientation Distribution Functions",
        Neuroimage, https://doi.org/10.1016/j.neuroimage.2024.120516
    """
    citations.add("poirier2024unified")
    citations.add("renauld2026tractography")
    sh_coeff = nib.load(force_ssst_fodf_params).get_fdata()

    logger.info("Applying unified filtering to generate asymmetric FORCE fODFs...")
    aodf = unified_filtering(
        sh_coeff,
        get_sphere(name=tracking_params["sphere"]),
        n_threads=structural_imap["n_threads"],
        low_mem=structural_imap["low_mem"],
    )

    return aodf, dict(
        Model=dict(
            Description=(
                "Asymmetric fODFs from unified filtering of "
                "FORCE-informed SSST CSD fODFs"
            ),
            URL="https://doi.org/10.1016/j.neuroimage.2024.120516",
        ),
        Description="White matter",
        OrientationEncoding=dict(
            EncodingAxis=3,
            Reference="xyz",
            AntipodalSymmetry=False,
            Type="sh",
            SphericalHarmonicBasis="descoteaux07",
            Sphere=tracking_params["sphere"],
        ),
        Source=force_ssst_fodf_params,
    )


@immlib.calc("brain_mask")
@as_file("_desc-brain_mask.nii.gz")
def brain_mask(structural_imap, b0):
    """
    full path to a nifti file containing the brain mask
    """
    return afd.read_resample_roi(
        structural_imap["t1w_brain_mask"], resample_to=b0, threshold=0.5
    ), dict(BrainMaskinT1w=structural_imap["t1w_brain_mask"])


@immlib.calc("bundle_dict", "reg_template", "tmpl_name")
def get_bundle_dict(
    b0,
    citations,
    bundle_info=None,
    reg_template_spec="mni_T1",
    reg_template_space_name="mni",
):
    """
    Dictionary defining the different bundles to be segmented,
    and a Nifti1Image containing the template for registration,
    and the name of the template space for file outputs

    Parameters
    ----------
    bundle_info : dict or BundleDict, optional
        A dictionary or BundleDict for use in segmentation.
        See `Defining Custom Bundle Dictionaries`
        in the `usage` section of pyAFQ's documentation for details.
        If None, will get all appropriate bundles for the chosen
        segmentation algorithm.
        Default: None
    reg_template_spec : str, or Nifti1Image, optional
        The target image data for registration.
        Can either be a Nifti1Image, a path to a Nifti1Image, or
        if "mni_T2", "dti_fa_template", "hcp_atlas", or "mni_T1",
        image data will be loaded automatically.
        If "hcp_atlas" is used, slr registration will be used
        and reg_subject should be "subject_sls".
        Default: "mni_T1"
    reg_template_space_name : str, optional
        Name to use in file names for the template space.
        Default: "mni"
    """
    if not isinstance(reg_template_spec, str) and not isinstance(
        reg_template_spec, nib.Nifti1Image
    ):
        raise TypeError("reg_template must be a str or Nifti1Image")

    if bundle_info is not None and not (
        (isinstance(bundle_info, dict)) or (isinstance(bundle_info, abd.BundleDict))
    ):
        raise TypeError(("bundle_info must be a dict, or a BundleDict"))

    if bundle_info is None:
        bundle_info = abd.default_bd() + abd.slf_bd() + abd.callosal_bd()

    if isinstance(reg_template_spec, nib.Nifti1Image):
        reg_template = reg_template_spec
    else:
        img_l = reg_template_spec.lower()
        if img_l == "mni_t2":
            reg_template = afd.read_mni_template(mask=True, weight="T2w")
        elif img_l == "mni_t1":
            reg_template = afd.read_mni_template(mask=True, weight="T1w")
        elif img_l == "dti_fa_template":
            reg_template = afd.read_ukbb_fa_template(mask=True)
        elif img_l == "hcp_atlas":
            reg_template = afd.read_mni_template(mask=True)
        elif img_l == "pediatric":
            reg_template = afd.read_pediatric_templates()[
                "UNCNeo-withCerebellum-for-babyAFQ"
            ]
        else:
            reg_template = nib.load(reg_template_spec)

    if isinstance(bundle_info, abd.BundleDict):
        bundle_dict = bundle_info.copy()
    else:
        bundle_dict = abd.BundleDict(bundle_info, resample_to=reg_template)

    if bundle_dict.resample_subject_to:
        bundle_dict.resample_subject_to = b0

    citations.update(bundle_dict.citations)

    return bundle_dict, reg_template, reg_template_space_name


def get_data_plan(kwargs):
    if "scalars" in kwargs and not (
        isinstance(kwargs["scalars"], list)
        and isinstance(kwargs["scalars"][0], (str, Definition))
    ):
        raise TypeError("scalars must be a list of strings/scalar definitions")

    data_tasks = with_name(
        [
            get_data_gtab,
            b0,
            b0_mask,
            t1w_over_b0,
            t1w_over_log_b0,
            brain_mask,
            dti_fit,
            dki_fit,
            fwdti_fit,
            anisotropic_power_map,
            csd_anisotropic_index,
            csd_aodf,
            csd_aodf_asi,
            csd_aodf_opm,
            dti_fa,
            dti_lt,
            dti_cfa,
            dti_pdd,
            dti_md,
            dki_kt,
            dki_lt,
            dki_fa,
            gq,
            opdt_params,
            opdt_pmap,
            opdt_ai,
            csa_params,
            csa_pmap,
            csa_ai,
            fwdti_fa,
            fwdti_md,
            fwdti_fwf,
            msdki_fit,
            msdki_params,
            msdki_msd,
            msdki_msk,
            dki_md,
            dki_awf,
            dki_mk,
            dki_mkt,
            dki_kfa,
            dki_cfa,
            dki_ga,
            dki_rd,
            dti_ga,
            dti_rd,
            dti_ad,
            dki_ad,
            dki_rk,
            dki_ak,
            test_mkcurve,
            dti_params,
            dki_params,
            fwdti_params,
            dki_cl,
            dki_cp,
            dki_cs,
            rumba_params,
            csd_params,
            get_bundle_dict,
            force_params,
            force_msmt_fodf,
            force_ssst_fodf,
            force_ssst_aodf,
        ]
    )

    if "scalars" not in kwargs:
        bvals, _ = read_bvals_bvecs(kwargs["bval_file"], kwargs["bvec_file"])
        if len(dpg.unique_bvals_magnitude(bvals)) > 2:
            kwargs["scalars"] = [
                "dki_fa",
                "dki_md",
                "dki_mkt",
                "t1w_over_log_b0",
            ]
        else:
            kwargs["scalars"] = ["dti_fa", "dti_md", "t1w_over_log_b0"]
    else:
        scalars = []
        for scalar in kwargs["scalars"]:
            if isinstance(scalar, str):
                scalars.append(scalar.lower())
            else:
                scalars.append(scalar)
        kwargs["scalars"] = scalars

    return immlib.plan(**data_tasks)
