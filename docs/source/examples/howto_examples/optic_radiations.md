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

# How to add new bundles into pyAFQ (Optic Radiations Example)

pyAFQ is designed to be customizable and extensible. This example shows how you
can customize it to define a new bundle based on a definition of waypoint and
endpoint ROIs of your design.

In this case, we add the optic radiations, based on work by Caffara et al. [^1],
[^2]. The optic radiations (OR) are the primary projection of visual information
from the lateral geniculate nucleus of the thalamus to the primary visual
cortex. Studying the optic radiations with dMRI provides a linkage between white
matter tissue properties, visual perception and behavior, and physiological
responses of the visual cortex to visual stimulation.

We start by importing some of the components that we need for this example and
fixing the random seed for reproducibility

```{code-cell} ipython3
import os.path as op
import plotly
import numpy as np
import shutil

from AFQ.api.group import GroupAFQ
import AFQ.api.bundle_dict as abd
import AFQ.data.fetch as afd
from AFQ.definitions.image import ImageFile, RoiImage
from AFQ.definitions.mapping import AntsMap
import AFQ.utils.streamlines as aus
np.random.seed(1234)
```

## Get dMRI data

We will analyze one subject from the Healthy Brain Network Processed Open
Diffusion Derivatives dataset (HBN-POD2) [^3], [^4]. We'll use a fetcher to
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

The ROIs for the case can be downloaded using a custom fetcher which saves
the ROIs to a folder and creates a dictionary of paths to the ROIs:

```{code-cell} ipython3
or_rois = afd.read_or_templates()

bundles = abd.OR_bd()
```

Custom bundle definitions such as the OR, and the standard BundleDict can be
combined through addition. To get both the OR and the standard bundles, we
would execute the following code:

```python
bundles = bundles + abd.default_bd()
```

In this case, we will skip this and generate just the OR.

```{code-cell} ipython3

```

## Define GroupAFQ object

HBN POD2 have been processed with qsiprep [^5]. This means that a brain mask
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
    output_dir=op.join(study_dir, "derivatives", "afq_or"),
    tracking_params={"n_seeds": 4,
                     "random_seeds": False,
                     "directions": "prob",
                     "odf_model": "CSD",
                     "seed_mask": RoiImage()},
    bundle_info=bundles)

my_afq.export_all()
```

## Visualize a montage

One way to examine the output of the pyAFQ pipeline is by creating a montage
of images of a particular bundle across a group of participants (or, in this
case, the one participant that was analyzed).

:::{note}
The montage file is copied to the present working directory so that it gets
properly rendered into the web-page containing this example. It is not
necessary to do this when running this type of analysis.
:::

```{code-cell} ipython3
my_afq.combine_bundle("Left Optic Radiation")
montage = my_afq.group_montage(
    "Left Optic Radiation",
    (1, 1), "Axial", "left")
shutil.copy(montage[0], op.split(montage[0])[-1])
```

## Interactive bundle visualization
Another way to examine the outputs is to export the individual bundle
figures, which show the streamlines, as well as the ROIs used to define the
bundle. This is an html file, which contains an interactive figure that can
be navigated, zoomed, rotated, etc.

```{code-cell} ipython3
bundle_html = my_afq.export("indiv_bundles_figures")
plotly.io.show(bundle_html["NDARAA948VFH"]["Left Optic Radiation"])
```

## References

[^1]: Caffarra S, Joo SJ, Bloom D, Kruper J, Rokem A, Yeatman JD. Development
    of the visual white matter pathways mediates development of
    electrophysiological responses in visual cortex. Hum Brain Mapp.
    2021;42(17):5785-5797.

[^2]: Caffarra S, Kanopka K, Kruper J, Richie-Halford A, Roy E, Rokem A,
    Yeatman JD. Development of the alpha rhythm is linked to visual white
    matter pathways and visual detection performance. bioRxiv.
    doi:10.1101/2022.09.03.506461

[^3]: Alexander LM, Escalera J, Ai L, et al. An open resource for
    transdiagnostic research in pediatric mental health and learning
    disorders. Sci Data. 2017;4:170181.

[^4]: Richie-Halford A, Cieslak M, Ai L, et al. An analysis-ready and quality
    controlled resource for pediatric brain white-matter research. Scientific
    Data. 2022;9(1):1-27.

[^5]: Cieslak M, Cook PA, He X, et al. QSIPrep: an integrative platform for
    preprocessing and reconstructing diffusion MRI data. Nat Methods.
    2021;18(7):775-778.

:::{only} html
{download}`Download as Jupyter Notebook <optic_radiations.ipynb>`
:::
