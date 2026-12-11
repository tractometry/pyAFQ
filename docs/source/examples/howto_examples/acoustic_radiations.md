---
file_format: mystnb
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
language_info:
  name: python
  pygments_lexer: ipython3
mystnb:
  execution_mode: 'off'
---

# How to add new bundles into pyAFQ (Acoustic Radiations Example)

pyAFQ is designed to be customizable and extensible. This example shows how you
can customize it to define a new bundle based on a definition of waypoint and
endpoint ROIs of your design. In this case, we add the acoustic radiations.

We start by importing some of the components that we need for this example and
fixing the random seed for reproducibility

```{code-cell} ipython3
import os.path as op
import plotly
import numpy as np

from AFQ.api.group import GroupAFQ
import AFQ.api.bundle_dict as abd
import AFQ.data.fetch as afd
from AFQ.definitions.image import ImageFile, RoiImage
from AFQ.definitions.mapping import AntsMap
np.random.seed(1234)
```

## Get dMRI data

We will analyze one subject from the Healthy Brain Network Processed Open
Diffusion Derivatives dataset (HBN-POD2) [^1], [^2]. We'll use a fetcher to
get preprocessed dMRI data for one of the >2,000 subjects in that study. The
data gets organized into a BIDS-compatible format in the `~/AFQ_data/HBN`
folder:

```{code-cell} ipython3
study_dir = afd.fetch_hbn_preproc(["NDARAA948VFH"])[1]
```

## Define custom `BundleDict` object
The `BundleDict` object holds information about "include" and "exclude" ROIs,
as well as endpoint ROIS, and whether the bundle crosses the midline. In this
case, the ROIs are all defined in the MNI template space that is used as the
default template space in pyAFQ, but, in principle, other template spaces
could be used.

The ROIs for this case can be downloaded using a custom fetcher which saves
the ROIs to a folder and creates a dictionary of paths to the ROIs.

```{code-cell} ipython3
ar_rois = afd.read_ar_templates()

path_to_thal_l = ar_rois["AAL_Thal_L"]
path_to_sup_temp_l = ar_rois["AAL_TempSup_L"]
path_to_thal_r = ar_rois["AAL_Thal_R"]
path_to_sup_temp_r = ar_rois["AAL_TempSup_R"]
```

However, if you have ROIs that you would like to use as start/end ROIs for a
bundle, you can provide a file-system path to the files that contain these
ROIs. These paths are then provided as inputs to create a bundle dictionary:

```{code-cell} ipython3
bundles = abd.BundleDict({
    "Left Acoustic Radiation": {
        "start": path_to_thal_l,
        "end": path_to_sup_temp_l,
        "cross_midline": False,
    },
    "Right Acoustic Radiation": {
        "start": path_to_thal_r,
        "end": path_to_sup_temp_r,
        "cross_midline": False
    }
})
```

## Define GroupAFQ object

HBN POD2 have been processed with qsiprep [^3]. This means that a brain mask
has already been computed for them. These data also have a mapping to the MNI
template calculated for them, which we use here instead of having pyAFQ
calculate its own, by passing `mapping_definition=AntsMap(sub_space="T1w")`.
(HBN POD2 was processed with an older version of qsiprep, which labels the
subject space "T1w" rather than "ACPC"). Note that this functionality requires
the `antspyx` software, which can be installed together with pyAFQ using the
`pip install 'pyAFQ[examples]'` (or `pip install 'pyAFQ[ants]'` /
`pip install 'pyAFQ[all]'`) option.

For tractography, we use CSD-based probabilistic tractography seeding
extensively (`n_seeds=4` means 81 seeds per voxel!), but only within the ROIs
and not throughout the white matter. This is controlled by passing
`"seed_mask": RoiImage()` in the `tracking_params` dict. The custom bundles
are passed as `bundle_info=bundles`. The call to `my_afq.export_all()`
initiates the pipeline.

```{code-cell} ipython3
my_afq = GroupAFQ(
    bids_path=study_dir,
    dwi_preproc_pipeline="qsiprep",
    participant_labels=["NDARAA948VFH"],
    mapping_definition=AntsMap(sub_space="T1w"),
    output_dir=op.join(study_dir, "derivatives", "afq_ar"),
    tracking_params={"n_seeds": 4,
                     "random_seeds": False,
                     "directions": "prob",
                     "odf_model": "CSD",
                     "seed_mask": RoiImage(use_endpoints=True)},
    bundle_info=bundles)

my_afq.export_all()
```

## Interactive bundle visualization
Another way to examine the outputs is to export the individual bundle
figures, which show the streamlines, as well as the ROIs used to define the
bundle. This is an html file, which contains an interactive figure that can
be navigated, zoomed, rotated, etc.

```{code-cell} ipython3
bundle_html = my_afq.export("indiv_bundles_figures")
plotly.io.show(bundle_html["NDARAA948VFH"]["Left Acoustic Radiation"])
```

## References

[^1]: Alexander LM, Escalera J, Ai L, et al. An open resource for
    transdiagnostic research in pediatric mental health and learning
    disorders. Sci Data. 2017;4:170181.

[^2]: Richie-Halford A, Cieslak M, Ai L, et al. An analysis-ready and quality
    controlled resource for pediatric brain white-matter research. Scientific
    Data. 2022;9(1):1-27.

[^3]: Cieslak M, Cook PA, He X, et al. QSIPrep: an integrative platform for
    preprocessing and reconstructing diffusion MRI data. Nat Methods.
    2021;18(7):775-778.

:::{only} html
{download}`Download as Jupyter Notebook <acoustic_radiations.ipynb>`
:::
