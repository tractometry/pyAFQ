import os.path as op

import dipy.data as dpd
import dipy.data.fetcher as fetcher
import nibabel as nib
import numpy as np
import numpy.testing as npt
import pytest
from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.stats.analysis import afq_profile

import AFQ.api.bundle_dict as abd
import AFQ.data.fetch as afd
import AFQ.recognition.cleaning as abc
from AFQ.recognition.recognize import recognize

dpd.fetch_stanford_hardi()
hardi_dir = op.join(fetcher.dipy_home, "stanford_hardi")
hardi_fdata = op.join(hardi_dir, "HARDI150.nii.gz")
hardi_img = nib.load(hardi_fdata)
hardi_fbval = op.join(hardi_dir, "HARDI150.bval")
hardi_fbvec = op.join(hardi_dir, "HARDI150.bvec")
file_dict = afd.read_stanford_hardi_tractography()
reg_template = afd.read_mni_template()
mapping = file_dict["mapping"]
streamlines = file_dict["tractography_subsampled"]
tg = StatefulTractogram(streamlines, hardi_img, Space.RASMM)
streamlines = tg.streamlines
templates = afd.read_templates()
cst_r_curve_ref = StatefulTractogram(
    [
        [
            [4.09933186, -27.86049652, -8.57825184],
            [4.18979505, -27.30110527, -7.7542993],
            [4.31947752, -26.78867352, -6.90792487],
            [4.48837897, -26.32320413, -6.03912657],
            [4.74019388, -25.95165819, -5.14551435],
            [4.99200908, -25.58011067, -4.25190286],
            [5.29724114, -25.17955789, -3.39071481],
            [5.70181712, -24.72099485, -2.60239253],
            [6.10747528, -24.18646430, -1.8638705],
            [6.56050014, -23.51795578, -1.27745605],
        ]
    ],
    reg_template,
    Space.RASMM,
)

bundles = {
    "Left Corticospinal": {
        "include": [templates["CST_roi1_L"], templates["CST_roi2_L"]],
        "prob_map": templates["CST_L_prob_map"],
        "cross_midline": None,
    },
    "Right Corticospinal": {
        "include": [templates["CST_roi1_R"], templates["CST_roi2_R"]],
        "prob_map": templates["CST_R_prob_map"],
        "curvature": {"sft": cst_r_curve_ref, "cut": True, "thresh": 45},
        "cross_midline": None,
    },
}


def test_segment():
    fiber_groups, _ = recognize(
        tg, hardi_img, mapping, bundles, reg_template, dist_to_waypoint=2
    )

    # We asked for 2 fiber groups:
    npt.assert_equal(len(fiber_groups), 2)
    # Here's one of them:
    CST_R_sl = fiber_groups["Right Corticospinal"]
    # Let's make sure there are streamlines in there:
    npt.assert_(len(CST_R_sl) > 0)
    # Calculate the tract profile for a volume of all-ones:
    tract_profile = afq_profile(
        np.ones(hardi_img.shape[:3]), CST_R_sl.streamlines, hardi_img.affine
    )
    npt.assert_almost_equal(tract_profile, np.ones(100))

    clean_sl = abc.clean_bundle(CST_R_sl)
    npt.assert_equal(len(clean_sl), len(CST_R_sl))


def test_segment_mixed_roi(tmp_path):
    ar_rois = afd.read_ar_templates()
    _, _, labels_img = dpd.read_stanford_labels()
    lv1_fname = str(tmp_path / "lv1.nii.gz")
    nib.save(
        nib.Nifti1Image(
            (labels_img.get_fdata() == 35).astype(np.float32),
            labels_img.affine,
        ),
        lv1_fname,
    )

    bundle_info = {
        "OR LV1": {
            "start": {"roi": ar_rois["AAL_Thal_L"], "space": "template"},
            "end": {"roi": lv1_fname, "space": "subject"},
            "space": "mixed",
        }
    }

    with pytest.raises(
        ValueError,
        match=(
            "When using mixed ROI bundle definitions, and subject space ROIs, "
            "resample_subject_to cannot be False."
        ),
    ):
        fiber_groups, _ = recognize(tg, hardi_img, mapping, bundle_info, reg_template)

    bundle_info = abd.BundleDict(bundle_info, resample_subject_to=hardi_fdata)
    fiber_groups, _ = recognize(
        tg,
        hardi_img,
        mapping,
        bundle_info,
        reg_template,
        dist_to_atlas=12,
    )

    npt.assert_equal(len(fiber_groups), 1)
    OR_LV1_sl = fiber_groups["OR LV1"]
    npt.assert_(len(OR_LV1_sl) == 6)

    fiber_groups, _ = recognize(
        tg,
        hardi_img,
        mapping,
        bundle_info,
        reg_template,
        dist_to_atlas=10,
    )

    npt.assert_equal(len(fiber_groups), 1)
    OR_LV1_sl = fiber_groups["OR LV1"]
    npt.assert_(len(OR_LV1_sl) == 2)


@pytest.mark.nightly
def test_segment_no_prob():
    # What if you don't have probability maps?
    bundles_no_prob = {
        "Left Corticospinal": {
            "include": [templates["CST_roi1_L"], templates["CST_roi2_L"]],
            "cross_midline": False,
        },
        "Right Corticospinal": {
            "include": [templates["CST_roi1_R"], templates["CST_roi2_R"]],
            "cross_midline": False,
        },
    }

    fiber_groups, _ = recognize(
        tg, hardi_img, mapping, bundles_no_prob, reg_template, dist_to_waypoint=2
    )

    # This condition should still hold
    npt.assert_equal(len(fiber_groups), 2)
    npt.assert_(len(fiber_groups["Right Corticospinal"]) > 0)


def test_segment_return_idx():
    # Test with the return_idx kwarg set to True:
    fiber_groups, _ = recognize(
        tg,
        hardi_img,
        mapping,
        bundles,
        reg_template,
        return_idx=True,
        dist_to_waypoint=2,
    )

    npt.assert_equal(len(fiber_groups), 2)
    npt.assert_(len(fiber_groups["Right Corticospinal"]["sl"]) > 0)
    npt.assert_(len(fiber_groups["Right Corticospinal"]["idx"]) > 0)
    for idx, sl in enumerate(fiber_groups["Right Corticospinal"]["sl"].streamlines):
        idx_sl = tg.streamlines[fiber_groups["Right Corticospinal"]["idx"]][idx]
        for node_idx, node in enumerate(sl):
            npt.assert_equal(node, idx_sl[node_idx])


@pytest.mark.nightly
def test_segment_clip_edges_api():
    # Test with the clip_edges kwarg set to True:
    fiber_groups, _ = recognize(
        tg,
        hardi_img,
        mapping,
        bundles,
        reg_template,
        clip_edges=True,
        clean_unclipped=True,
        dist_to_waypoint=2,
    )
    npt.assert_equal(len(fiber_groups), 2)
    npt.assert_(len(fiber_groups["Right Corticospinal"]) > 0)


def test_segment_reco():
    # get bundles for reco method
    bundles_reco = afd.read_hcp_atlas(16)
    bundle_names = ["CCMid"]
    for key in list(bundles_reco):
        if key not in bundle_names:
            bundles_reco.pop(key, None)

    # Try recobundles method
    fiber_groups, _ = recognize(
        tg,
        hardi_img,
        mapping,
        bundles_reco,
        reg_template,
        rng=np.random.RandomState(seed=8),
    )

    # This condition should still hold
    npt.assert_equal(len(fiber_groups), 1)
    npt.assert_(len(fiber_groups["CCMid"]) > 0)


def test_exclusion_ROI():
    slf_bundle = {
        "Left Superior Longitudinal": {
            "include": [templates["SLF_roi1_L"], templates["SLF_roi2_L"]],
            "cross_midline": None,
        }
    }

    # tractogram where 1 streamline goes through include ROIs only
    # and the other goes through both include and exclude ROIs
    slf_tg = StatefulTractogram(
        np.asarray(
            [
                [[8, 53, 39], [8, 50, 39], [8, 45, 39], [30, 41, 61], [28, 61, 38]],
                [[8, 53, 39], [8, 50, 39], [8, 45, 39], [30, 41, 62], [20, 44, 34]],
            ]
        ).astype(float),
        hardi_img,
        Space.VOX,
    )
    fiber_groups, _ = recognize(slf_tg, hardi_img, mapping, slf_bundle, reg_template)

    npt.assert_equal(len(fiber_groups["Left Superior Longitudinal"]), 2)

    slf_bundle["Left Superior Longitudinal"]["exclude"] = [templates["SLFt_roi2_L"]]

    fiber_groups, _ = recognize(slf_tg, hardi_img, mapping, slf_bundle, reg_template)

    npt.assert_equal(len(fiber_groups["Left Superior Longitudinal"]), 1)


def test_segment_sampled_streamlines():
    fiber_groups, _ = recognize(
        tg, hardi_img, mapping, bundles, reg_template, dist_to_waypoint=2
    )

    # Already using a subsampled tck
    # the Right Corticospinal has two streamlines and
    # Left Corticospinal has none
    npt.assert_(0 < len(fiber_groups["Right Corticospinal"]))

    # number of streamlines to sample
    nb_streamlines = int(len(tg) * 0.8)

    # sample and segment streamlines
    sampled_fiber_groups, _ = recognize(
        tg,
        hardi_img,
        mapping,
        bundles,
        reg_template,
        nb_streamlines=nb_streamlines,
        rng=2026,
        dist_to_waypoint=2,
    )

    # sampled streamlines should be subset of the original streamlines
    npt.assert_(
        np.all(
            np.isin(
                sampled_fiber_groups["Right Corticospinal"].streamlines._data,
                fiber_groups["Right Corticospinal"].streamlines._data,
            )
        )
    )

    # expect the number of resulting streamlines to be more than 0 but less
    # than default; given that random sample and given there are only two
    # streamlines less than equal
    npt.assert_(
        0
        <= len(sampled_fiber_groups["Right Corticospinal"])
        <= len(fiber_groups["Right Corticospinal"])
    )
