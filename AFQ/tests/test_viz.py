import nibabel as nib
import numpy as np
import numpy.testing as npt
import pytest
from dipy.io.stateful_tractogram import Space, StatefulTractogram

import AFQ.viz.utils as vut
from AFQ.utils.streamlines import SegmentedSFT

try:
    import fury  # noqa: F401

    from AFQ.viz.utils import Viz

    test_viz = True
except ImportError:
    test_viz = False


@pytest.mark.skipif(
    not test_viz, reason="Skipping viz tests, unable to import viz utils"
)
def test_viz_name_errors():
    Viz("fury")

    with pytest.raises(
        TypeError,
        match="Visualization backend contain"
        + " either 'plotly' or 'fury'. "
        + "It is currently set to plotli",
    ):
        Viz("plotli")


def test_bundles_sorted_by_displayed_name():
    img = nib.Nifti1Image(np.ones((10, 10, 10), dtype=np.float32), np.eye(4))
    streamline = np.linspace([2, 2, 2], [7, 7, 7], 10, dtype=np.float32)
    # Displayed names are upper case with spaces, so lower case names should
    # not end up after all others
    names = ["Right Arcuate", "my_bundle", "Left Arcuate", "Callosum Motor"]
    seg_sft = SegmentedSFT(
        {name: StatefulTractogram([streamline], img, Space.RASMM) for name in names}
    )

    displayed = [
        vut.display_string(name)
        for _, _, name, _ in vut.tract_generator(seg_sft, None, None, None, img)
    ]
    npt.assert_equal(
        displayed, ["CALLOSUM MOTOR", "LEFT ARCUATE", "MY BUNDLE", "RIGHT ARCUATE"]
    )
