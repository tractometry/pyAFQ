import logging

import immlib
import nibabel as nib
import numpy as np
from numba import get_num_threads

from AFQ.definitions.utils import Definition
from AFQ.nn.babyseg import run_babyseg
from AFQ.nn.brainchop import run_brainchop
from AFQ.nn.multiaxial import run_multiaxial
from AFQ.nn.synthseg import run_synthseg
from AFQ.tasks.decorators import as_file
from AFQ.tasks.utils import check_onnxruntime, with_name

logger = logging.getLogger("AFQ")


@immlib.calc("n_threads", "low_mem")
def configure_ncpus_nthreads(numba_n_threads=None, low_memory=False):
    """
    Configure the number of threads to use for Numba,
    and whether to use low-memory versions of algorithms
    where available

    Parameters
    ----------
    numba_n_threads : int, optional
        The number of threads to use for Numba and DIPY tracking.
        If None, uses the number of available CPUs minus one.
        Default: None
    low_memory : bool, optional
        Whether to use low-memory versions of algorithms
        where available.
        Default: False
    """
    if numba_n_threads is None:
        numba_n_threads = min(max(get_num_threads() - 1, 1), 32)

    return numba_n_threads, low_memory


@immlib.calc("onnx_kwargs")
def onnx_kwargs(onnx_execution_provider="CPUExecutionProvider", onnx_inter_threads=1):
    """
    The execution provider to use for onnx models

    Parameters
    ----------
    onnx_execution_provider : str, optional
        The execution provider to use for onnx models.
        By default this is set to CPUExecutionProvider
        which should work on all systems. If you have a
        compatible GPU and the appropriate onnxruntime installed
        you can set this to "CUDAExecutionProvider" or
        "OpenVINOExecutionProvider" for potentially faster
        inference.
        Default: "CPUExecutionProvider"
    onnx_inter_threads : int, optional
        The number of inter threads to use for onnx models.
        Increasing will increase memory usage significantly.
        Default: 1

    """
    try:
        import onnxruntime as ort
    except ImportError:
        # In this case, we can throw a more informative error
        # when the user tries to run a model
        # that requires onnxruntime
        return onnx_execution_provider
    if onnx_execution_provider not in ort.get_available_providers():
        logger.warning(
            f"{onnx_execution_provider} is not available. "
            f"Available providers are: {ort.get_available_providers()}. "
            "Falling back to CPUExecutionProvider."
        )
        onnx_execution_provider = "CPUExecutionProvider"
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.inter_op_num_threads = onnx_inter_threads
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False

    if onnx_execution_provider == "CUDAExecutionProvider":
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True)
        onnx_execution_provider = (
            "CUDAExecutionProvider",
            {
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
                "cudnn_conv_use_max_workspace": "0",
            },
        )
    elif onnx_execution_provider == "CPUExecutionProvider":
        onnx_execution_provider = (
            "CPUExecutionProvider",
            {"arena_extend_strategy": "kSameAsRequested"},
        )

    onnx_kwargs = {"providers": [onnx_execution_provider], "sess_options": options}

    return {"onnx_kwargs": onnx_kwargs}


@immlib.calc("babyseg_model")
@as_file(suffix="_model-babyseg_probseg.nii.gz", subfolder="nn")
def babyseg_model(t1_file, citations, onnx_kwargs):
    """
    full path to the babyseg model segmentations

    References
    ----------
    [1] Hoffmann M, Zöllei L, Dalca AV. "Deep infant brain segmentation from
        multi-contrast MRI." Asilomar Conference on Signals, Systems, and
        Computers, 2025, pp. 974-981. https://arxiv.org/abs/2512.05114
    [2] Hoffmann M. "Domain-randomized deep learning for neuroimage analysis."
        IEEE Signal Processing Magazine, 42(4):78-90, 2025.
        https://arxiv.org/abs/2507.13458
    """
    citations.add("hoffmann2025deep")
    citations.add("hoffmann2025domain")
    ort = check_onnxruntime(
        "BabySeg",
        "Or, provide your own segmentations using PVEImage or PVEImages.",
    )
    t1_img = nib.load(t1_file)
    predictions = run_babyseg(ort, t1_img, onnx_kwargs)
    return predictions, dict(T1w=t1_file)


@immlib.calc("synthseg_model")
@as_file(suffix="_model-synthseg2_probseg.nii.gz", subfolder="nn")
def synthseg_model(t1_file, citations, onnx_kwargs):
    """
    full path to the synthseg2 model segmentations

    References
    ----------
    [1] Billot, Benjamin, et al. "Robust machine learning segmentation
        for large-scale analysis of heterogeneous clinical brain MRI
        datasets." Proceedings of the National Academy of Sciences 120.9
        (2023): e2216399120.
    [2] Billot, Benjamin, et al. "SynthSeg: Segmentation of brain MRI scans
        of any contrast and resolution without retraining." Medical image
        analysis 86 (2023): 102789.
    """
    citations.add("billot_synthseg_2023")
    citations.add("billot_robust_2023")
    ort = check_onnxruntime(
        "SynthSeg 2.0",
        "Or, provide your own segmentations using PVEImage or PVEImages.",
    )
    t1_img = nib.load(t1_file)
    predictions = run_synthseg(ort, t1_img, "synthseg2", onnx_kwargs)
    return predictions, dict(T1w=t1_file)


@immlib.calc("mx_model")
@as_file(suffix="_model-multiaxial_probseg.nii.gz", subfolder="nn")
def mx_model(t1_file, t1w_brain_mask, citations, onnx_kwargs):
    """
    full path to the multi-axial model for brain extraction
    outputs

    References
    ----------
    [1] Birnbaum, Andrew M., et al. "Full-head segmentation of MRI
        with abnormal brain anatomy: model and data release." Journal of
        Medical Imaging 12.5 (2025): 054001-054001.
    """
    citations.add("birnbaum2025full")
    ort = check_onnxruntime(
        "Multi-axial", "Or, provide your own segmentations using PVEImage or PVEImages."
    )
    t1_img = nib.load(t1_file)
    t1_mask = nib.load(t1w_brain_mask)
    predictions = run_multiaxial(ort, t1_img, onnx_kwargs)
    predictions = nib.Nifti1Image(
        predictions.get_fdata() * t1_mask.get_fdata(), t1_img.affine
    )
    return predictions, dict(T1w=t1_file, mask=t1w_brain_mask)


@immlib.calc("t1w_brain_mask")
@as_file(suffix="_desc-T1w_mask.nii.gz")
def t1w_brain_mask(synthseg_model, brain_mask_definition=None):
    """
    full path to a nifti file containing brain mask from T1w image

    Parameters
    ----------
    brain_mask_definition : instance from `AFQ.definitions.image`, optional
        This will be used to create
        the brain mask, which gets applied before registration to a
        template.
        If you want no brain mask to be applied, use FullImage.
        If None, use Synthseg model.
        Default: None

    References
    ----------
    [1] Billot, Benjamin, et al. "Robust machine learning segmentation
        for large-scale analysis of heterogeneous clinical brain MRI
        datasets." Proceedings of the National Academy of Sciences 120.9
        (2023): e2216399120.
    [2] Billot, Benjamin, et al. "SynthSeg: Segmentation of brain MRI scans
        of any contrast and resolution without retraining." Medical image
        analysis 86 (2023): 102789.
    """
    # Note that any case where brain_mask_definition is not None
    # is handled in get_structural_plan
    # This is just the default

    predictions = nib.load(synthseg_model)
    brain_mask = (predictions.get_fdata() > 0).astype(np.uint8)
    brain_mask_img = nib.Nifti1Image(brain_mask, predictions.affine)
    return brain_mask_img, dict(SynthsegPredictions=synthseg_model)


@immlib.calc("t1_masked")
@as_file(suffix="_desc-masked_T1w.nii.gz")
def t1_masked(t1_file, t1w_brain_mask):
    """
    full path to a nifti file containing the T1w masked
    """
    t1_img = nib.load(t1_file)
    t1_data = t1_img.get_fdata()
    t1_mask = nib.load(t1w_brain_mask)
    t1_data[t1_mask.get_fdata() == 0] = 0
    t1_img_masked = nib.Nifti1Image(t1_data, t1_img.affine)
    return t1_img_masked, dict(T1w=t1_file, BrainMask=t1w_brain_mask)


@immlib.calc("t1_subcortex")
@as_file(suffix="_desc-subcortex_probseg.nii.gz", subfolder="nn")
def t1_subcortex(t1_masked, citations, onnx_kwargs):
    """
    full path to a nifti file containing segmentation of
    subcortical structures from T1w image using Brainchop

    References
    ----------
    [1] Masoud, M., Hu, F., & Plis, S. (2023). Brainchop: In-browser MRI
        volumetric segmentation and rendering. Journal of Open Source
        Software, 8(83), 5098.
        https://doi.org/10.21105/joss.05098
    """
    ort = check_onnxruntime(
        "Brainchop Subcortical",
        "Or, provide your own segmentations using PVEImage or PVEImages.",
    )

    citations.add("masoud2023brainchop")

    t1_img_masked = nib.load(t1_masked)

    subcortical_img = run_brainchop(ort, t1_img_masked, "subcortical", onnx_kwargs)

    meta = dict(
        T1w=t1_masked,
        model="subcortical",
        labels=[
            "Unknown",
            "Cerebral-White-Matter",
            "Cerebral-Cortex",
            "Lateral-Ventricle",
            "Inferior-Lateral-Ventricle",
            "Cerebellum-White-Matter",
            "Cerebellum-Cortex",
            "Thalamus",
            "Caudate",
            "Putamen",
            "Pallidum",
            "3rd-Ventricle",
            "4th-Ventricle",
            "Brain-Stem",
            "Hippocampus",
            "Amygdala",
            "Accumbens-area",
            "VentralDC",
        ],
    )

    return subcortical_img, meta


def get_structural_plan(kwargs):
    structural_tasks = with_name(
        [
            mx_model,
            synthseg_model,
            babyseg_model,
            t1w_brain_mask,
            t1_subcortex,
            t1_masked,
            onnx_kwargs,
            configure_ncpus_nthreads,
        ]
    )

    bm_def = kwargs.get("brain_mask_definition", None)
    if bm_def is not None:
        if not isinstance(bm_def, Definition):
            raise TypeError("brain_mask_definition must be a Definition")
        structural_tasks["t1w_brain_mask_res"] = immlib.calc("t1w_brain_mask")(
            as_file(suffix=("_desc-T1w_mask.nii.gz"))(
                bm_def.get_image_getter("structural")
            )
        )

    return immlib.plan(**structural_tasks)
