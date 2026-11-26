# SPDX-License-Identifier: Apache-2.0
"""Unit tests for detect_scheme=auto routing (no camera, no ultralytics)."""
from __future__ import annotations

import unittest

from jaka_skill import config, detect

ALIASES = {"西红柿": "tomato", "土豆": "potato"}
HOM = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


class FakeModel:
    """Just the bit of the ultralytics model routing reads."""

    names = {0: "carrot", 1: "potato", 2: "tomato"}


def make_detector(scheme="auto", *, weights=True, vlm=True):
    cfg = detect.DetectConfig(
        detect_scheme=scheme,
        yolo_model_path="/tmp/best.pt" if weights else "",
        yolo_class_aliases=dict(ALIASES),
        vlm_base_url="https://example.invalid" if vlm else "",
        vlm_api_key="key" if vlm else "",
        vlm_model="model" if vlm else "",
    )
    det = detect.Detector(None, cfg)  # routing never touches the frame source
    if weights:
        det._load_model = lambda: FakeModel()
    else:
        def missing():
            raise RuntimeError("detection_failed: yolo backend unavailable "
                               "(model file not found)")
        det._load_model = missing
    return det


class AutoRouting(unittest.TestCase):
    def test_alias_resolves_to_weights_class(self):
        self.assertEqual(make_detector()._yolo_class_for("西红柿"), "tomato")

    def test_weights_class_name_itself_routes_to_yolo(self):
        self.assertEqual(make_detector()._yolo_class_for("tomato"), "tomato")

    def test_substring_of_weights_class_routes_to_yolo(self):
        self.assertEqual(make_detector()._yolo_class_for("potato chips"),
                         "potato")

    def test_name_outside_weights_routes_to_vlm(self):
        self.assertIsNone(make_detector()._yolo_class_for("苹果"))

    def test_missing_weights_routes_to_vlm(self):
        self.assertIsNone(make_detector(weights=False)._yolo_class_for("西红柿"))

    def test_auto_sends_covered_name_to_yolo(self):
        det = make_detector()
        det._detect_via_yolo = lambda name: {"message": f"yolo {name}"}
        det._detect_via_vlm = lambda name: {"message": f"vlm {name}"}
        self.assertEqual(det.detect("西红柿")["message"], "yolo 西红柿")
        self.assertEqual(det.detect("苹果")["message"], "vlm 苹果")

    def test_explicit_schemes_bypass_routing(self):
        det = make_detector("yolo")
        det._detect_via_yolo = lambda name: {"message": "yolo"}
        det._detect_via_vlm = lambda name: {"message": "vlm"}
        self.assertEqual(det.detect("苹果")["message"], "yolo")

        det = make_detector("vlm")
        det._detect_via_yolo = lambda name: {"message": "yolo"}
        det._detect_via_vlm = lambda name: {"message": "vlm"}
        self.assertEqual(det.detect("西红柿")["message"], "vlm")

    def test_auto_does_not_hide_a_missing_vlm(self):
        det = make_detector(vlm=False)
        with self.assertRaises(RuntimeError) as ctx:
            det.detect("苹果")
        self.assertIn("VLM not configured", str(ctx.exception))


class AutoConfig(unittest.TestCase):
    def test_scheme_is_accepted(self):
        cfg = config.SkillConfig.from_cfg({"detect_scheme": "auto"})
        self.assertEqual(cfg.detect_scheme, "auto")

    def test_unknown_scheme_still_defaults_to_vlm(self):
        cfg = config.SkillConfig.from_cfg({"detect_scheme": "nope"})
        self.assertEqual(cfg.detect_scheme, "vlm")

    def test_either_backend_alone_keeps_pick_ready(self):
        vlm_only = config.SkillConfig.from_cfg({
            "detect_scheme": "auto",
            "homography_matrix": HOM,
            "vlm_base_url": "https://example.invalid",
            "vlm_api_key": "key",
            "vlm_model": "model",
        })
        self.assertEqual(vlm_only.pick_error, "")

    def test_neither_backend_names_both(self):
        none = config.SkillConfig.from_cfg({
            "detect_scheme": "auto",
            "homography_matrix": HOM,
        })
        self.assertIn("yolo_model_path", none.pick_error)
        self.assertIn("vlm_base_url", none.pick_error)

    def test_explicit_yolo_scheme_still_demands_weights(self):
        cfg = config.SkillConfig.from_cfg({
            "detect_scheme": "yolo",
            "homography_matrix": HOM,
            "vlm_base_url": "https://example.invalid",
            "vlm_api_key": "key",
            "vlm_model": "model",
        })
        self.assertIn("yolo_model_path", cfg.pick_error)

    def test_vlm_refine_crop_defaults_on_and_parses_off(self):
        self.assertTrue(config.SkillConfig.from_cfg({}).vlm_refine_crop)
        self.assertFalse(config.SkillConfig.from_cfg(
            {"vlm_refine_crop": "false"}).vlm_refine_crop)
        self.assertFalse(config.SkillConfig.from_cfg(
            {"vlm_refine_crop": False}).vlm_refine_crop)


class _Frame:
    """Stands in for CameraFrames: hands back the fixture frame."""

    def __init__(self, frame):
        self._frame = frame

    def frame(self, max_age_s, wait_s=0.0):
        return self._frame


def vlm_detector(replies, *, refine=True):
    """A Detector whose model calls are served from `replies` (a callable
    returning the JSON content per call)."""
    cfg = detect.DetectConfig(
        detect_scheme="vlm", vlm_base_url="https://example.invalid",
        vlm_api_key="key", vlm_model="model", vlm_refine_crop=refine)
    import numpy as np
    det = detect.Detector(_Frame(np.zeros((720, 1280, 3), np.uint8)), cfg)
    det._vlm_ask = replies
    return det


class VlmPath(unittest.TestCase):
    def test_coarse_call_is_offset_free_and_returns_confidence(self):
        det = vlm_detector(lambda image, prompt: {
            "present": True, "bbox": [100, 100, 200, 160], "confidence": 0.8})
        out = det._detect_via_vlm("blue block")
        self.assertEqual(out["bbox_2d"], [100, 100, 200, 160])
        self.assertEqual(out["confidence"], 0.8)

    def test_refine_crop_is_offset_back_to_frame_pixels(self):
        # Coarse box at (380,330)-(520,430); the crop's local box maps back.
        calls = []

        def ask(image, prompt):
            calls.append(image.shape[:2])
            if len(calls) == 1:
                return {"present": True, "bbox": [380, 330, 520, 430],
                        "confidence": 0.5}
            # tighter box, still overlapping the coarse one (IoU ~0.39)
            return {"present": True, "bbox": [100, 75, 190, 135],
                    "confidence": 0.9}

        out = vlm_detector(ask)._detect_via_vlm("blue block")
        # pad = half the coarse extent, clamped to the 1280x720 frame:
        # x 380-70..520+70, y 330-50..430+50  ->  crop at (310, 280).
        self.assertEqual(calls[1], (201, 281))  # cropped image is smaller
        self.assertEqual(out["bbox_2d"], [410.0, 355.0, 500.0, 415.0])
        self.assertEqual(out["confidence"], 0.9)

    def test_disagreeing_refine_keeps_coarse_box(self):
        calls = []

        def ask(image, prompt):
            calls.append(1)
            if len(calls) == 1:
                return {"present": True, "bbox": [380, 330, 520, 430]}
            return {"present": True, "bbox": [10, 10, 40, 40]}  # no overlap

        out = vlm_detector(ask)._detect_via_vlm("blue block")
        self.assertEqual(out["bbox_2d"], [380, 330, 520, 430])  # coarse kept

    def test_refine_failure_never_fails_a_found_coarse_result(self):
        calls = []

        def ask(image, prompt):
            calls.append(1)
            if len(calls) == 1:
                return {"present": True, "bbox": [380, 330, 520, 430]}
            return {"present": False}  # close-up miss -> fall back

        out = vlm_detector(ask)._detect_via_vlm("blue block")
        self.assertEqual(out["bbox_2d"], [380, 330, 520, 430])

    def test_refine_disabled_sends_only_one_call(self):
        calls = []

        def ask(image, prompt):
            calls.append(1)
            return {"present": True, "bbox": [380, 330, 520, 430]}

        vlm_detector(ask, refine=False)._detect_via_vlm("blue block")
        self.assertEqual(len(calls), 1)

    def test_fenced_and_out_of_range_bbox_is_parsed_and_clamped(self):
        det = vlm_detector(lambda image, prompt: detect._json_object(
            '```json\n{"present":true,"bbox":[-5,10,2000,900]}\n```'))
        out = det._detect_via_vlm("blue block")
        self.assertEqual(out["bbox_2d"], [0.0, 10.0, 1279.0, 719.0])
        self.assertEqual(out["confidence"], 1.0)  # absent -> default

    def test_degenerate_bbox_fails_cleanly(self):
        det = vlm_detector(lambda image, prompt: {
            "present": True, "bbox": [100, 100, 100.5, 160]}, refine=False)
        with self.assertRaises(RuntimeError) as ctx:
            det._detect_via_vlm("blue block")
        self.assertIn("degenerate", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
