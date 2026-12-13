"""Unit tests for the corrected software path (stdlib unittest, no data files needed).

    python -m unittest discover -s tests -v
"""
import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np, torch

from kicksight.paths import ROOT
from kicksight.actions import features as D
from kicksight.actions.model import ActionHead
from kicksight.calibration import ptz_refit as RC
def toy_source(F=200, support=None):
    """Two players (one walking, one static) and a ball rolling along y=0."""
    bf = np.arange(F)
    return dict(num_frames=F, p_frame=np.r_[bf, bf], p_tid=np.r_[np.zeros(F), np.ones(F)].astype(int),
                p_x=np.r_[np.linspace(-10, 10, F), np.full(F, 40.0)], p_y=np.zeros(2 * F),
                b_frame=bf, b_x=bf * 0.1 - 10, b_y=np.zeros(F), support=support)


class Timeline(unittest.TestCase):
    def test_row_is_absolute_frame(self):
        ft = D.build_features(**toy_source(100))
        self.assertEqual(len(ft["ball_mask"]), 100)
        self.assertAlmostEqual(ft["ball_feat"][50, 0] * D.PW - D.PW / 2, -5.0, places=3)

    def test_unsupported_frames_are_empty(self):
        sup = np.r_[np.ones(150, bool), np.zeros(50, bool)]
        ft = D.build_features(**toy_source(200, sup))
        self.assertFalse(ft["ball_mask"][160:].any()); self.assertFalse(ft["player_mask"][160:].any())
        self.assertTrue(ft["ball_mask"][:150].all())

    def test_out_of_range_frames_ignored(self):
        s = toy_source(50); s["b_frame"] = np.r_[s["b_frame"], [-3, 999]]
        s["b_x"] = np.r_[s["b_x"], [0, 0]]; s["b_y"] = np.r_[s["b_y"], [0, 0]]
        self.assertEqual(D.build_features(**s)["ball_mask"].sum(), 50)

    def test_players_sorted_nearest_to_ball(self):
        ft = D.build_features(**toy_source())
        self.assertLess(ft["player_feat"][10, 0, 8], ft["player_feat"][10, 1, 8])

    def test_bbox_size_features_zero(self):
        self.assertFalse(D.build_features(**toy_source())["player_feat"][..., 2:4].any())

    def test_near_support_dilates_half_second(self):
        s = np.zeros(100, bool); s[50] = True
        n = D.near_support(s)
        self.assertTrue(n[40] and n[60]); self.assertFalse(n[30] or n[70])


class Interpolation(unittest.TestCase):
    def _gap(self, gap):
        s = toy_source(200); keep = (s["b_frame"] < 50) | (s["b_frame"] >= 50 + gap)
        for k in ("b_frame", "b_x", "b_y"): s[k] = s[k][keep]
        return D.build_features(**s)

    def test_short_gap_filled(self):
        ft = self._gap(10); self.assertTrue(ft["ball_mask"][55])
        self.assertAlmostEqual(ft["ball_feat"][55, 0] * D.PW - D.PW / 2, -4.5, places=2)

    def test_long_gap_not_filled(self):
        self.assertFalse(self._gap(40)["ball_mask"][60])

    def test_no_extrapolation_at_ends(self):
        v = D._fill_short_gaps(np.array([np.nan, 1.0, np.nan, 3.0, np.nan]), 25)
        self.assertTrue(np.isnan(v[0]) and np.isnan(v[4])); self.assertEqual(v[2], 2.0)

    def test_velocity_is_per_second(self):
        ft = D.build_features(**toy_source())            # ball moves 0.1 m per frame = 2.5 m/s
        self.assertAlmostEqual(ft["ball_feat"][100, 4] * D.PW, 2.5, places=2)

    def test_ball_speed_clipped(self):
        s = toy_source(100); s["b_x"] = np.where(s["b_frame"] < 50, -40.0, 40.0)
        ft = D.build_features(**s)
        sp = np.hypot(ft["ball_feat"][:, 4] * D.PW, ft["ball_feat"][:, 5] * D.PH)
        self.assertLessEqual(sp.max(), D.MAX_BALL_SPEED + 1e-3)

    def test_central_diff_nan_at_borders(self):
        d = D._central_diff(np.arange(10.0), 2)
        self.assertTrue(np.isnan(d[:2]).all() and np.isnan(d[-2:]).all()); self.assertEqual(d[5], 1.0)


class BallTrack(unittest.TestCase):
    def test_consistent_chain_beats_confident_teleport(self):
        fr = np.r_[np.arange(30), [10, 11, 12]]
        xy = np.r_[np.c_[np.arange(30) * 5.0, np.zeros(30)], [[900, 500]] * 3]
        k = D.select_ball_track(fr, xy, np.r_[np.full(30, .5), np.full(3, .9)])
        self.assertTrue(k[:30].all()); self.assertFalse(k[30:].any())

    def test_one_detection_per_frame(self):
        fr = np.repeat(np.arange(40), 2); xy = np.c_[np.tile([100.0, 600.0], 40), np.zeros(80)]
        k = D.select_ball_track(fr, xy, np.tile([0.8, 0.3], 40))
        self.assertTrue((np.bincount(fr[k]) <= 1).all()); self.assertEqual(k.sum(), 40)

    def test_short_isolated_chain_dropped(self):
        k = D.select_ball_track(np.array([0, 1, 500, 501]), np.zeros((4, 2)), np.full(4, 0.9), min_len=5)
        self.assertFalse(k.any())

    def test_speed_outlier_removed(self):
        fr = np.arange(10); xy = np.c_[fr * 0.2, np.zeros(10)]; xy[5] = [40, 0]
        ok = D._drop_speed_outliers(fr, xy)
        self.assertFalse(ok[5]); self.assertEqual(ok.sum(), 9)


class Labels(unittest.TestCase):
    def test_label_map_follows_proposal(self):
        self.assertEqual({k for k, v in D.LABEL_MAP.items() if v == 0}, {"PASS", "HIGH PASS", "CROSS", "THROW IN"})
        self.assertEqual(D.LABEL_MAP["SHOT"], 1); self.assertEqual(D.LABEL_MAP["GOAL"], 2)
        for other in ("DRIVE", "HEADER", "FREE KICK", "OUT"):
            self.assertNotIn(other, D.LABEL_MAP)

    def test_load_events_ms_and_frame_fields(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "l.json"
            json.dump({"annotations": [{"label": "PASS", "position": "2000"}, {"label": "Shot", "frame": 7},
                                       {"label": "DRIVE", "position": "100"}, {"label": "GOAL", "position": "99999999"}]}, open(p, "w"))
            self.assertEqual(D.load_events(p, 1000), [(7, 1), (50, 0)])

    def test_targets_peak_at_event(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "l.json"; json.dump({"annotations": [{"label": "PASS", "frame": 100}]}, open(p, "w"))
            g = D.make_game("g", toy_source(), p)
        self.assertEqual(g.targets[100, 0], 1.0); self.assertEqual(int(np.argmax(g.targets[:, 0])), 100)
        self.assertFalse(g.targets[:, 1:].any()); self.assertEqual(g.targets[150, 0], 0.0)


class Matching(unittest.TestCase):
    def test_one_to_one_within_tolerance(self):
        self.assertEqual(D.match_events([10, 12, 100], [11, 101, 300]), (2, 1, 1))

    def test_tolerance_boundary(self):
        self.assertEqual(D.match_events([25], [0]), (1, 0, 0)); self.assertEqual(D.match_events([26], [0]), (0, 1, 1))

    def test_empty_inputs(self):
        self.assertEqual(D.match_events([], [5]), (0, 0, 1)); self.assertEqual(D.match_events([5], []), (0, 1, 0))

    def test_prf(self):
        p, r, f = D.prf(2, 2, 0); self.assertEqual((p, r), (0.5, 1.0)); self.assertAlmostEqual(f, 2 / 3)
        self.assertEqual(D.prf(0, 0, 0), (0.0, 0.0, 0.0))

    def test_peaks_respect_nms_and_threshold(self):
        p = np.array([0, .9, 0, .8, 0, 0, 0, .7, 0, .2, 0])
        self.assertEqual([f for f, _ in D.pick_peaks(p, .5, 3)], [1, 7])
        self.assertEqual([f for f, _ in D.pick_peaks(p, .5, 1)], [1, 3, 7])

    def test_plateau_gives_single_peak(self):
        self.assertEqual(len(D.pick_peaks(np.array([0, .6, .6, .6, 0]), .5, 1)), 1)


class GoalRule(unittest.TestCase):
    def _feats(self, ball_x, support):
        F = len(ball_x)
        return D.build_features(F, np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0),
                                np.arange(F), ball_x, np.zeros(F), support=support)

    def test_ball_in_net_then_kickoff_scores_high(self):
        F = 4000; x = np.full(F, 20.0); x[1000:1060] = 54.0; x[2500:2600] = 0.0
        sup = np.ones(F, bool); sup[1100:2400] = False
        s = D.goal_rule_score(self._feats(x, sup))
        self.assertEqual((s > 0).sum(), 1); f = int(np.argmax(s))
        self.assertLess(abs(f - 1000), 25); self.assertGreater(s[f], 0.8)

    def test_midfield_play_gives_no_candidate(self):
        self.assertFalse(D.goal_rule_score(self._feats(np.full(2000, 10.0), np.ones(2000, bool))).any())

    def test_ball_far_behind_goal_is_not_a_goal(self):
        x = np.full(2000, 20.0); x[500:560] = 70.0          # a shot over the bar projects far behind the line
        self.assertFalse(D.goal_rule_score(self._feats(x, np.ones(2000, bool))).any())


class ModelAndCheckpoint(unittest.TestCase):
    def _batch(self, B=2, W=75):
        g = torch.Generator().manual_seed(0)
        return (torch.randn(B, W, 24, 9, generator=g), torch.rand(B, W, 24, generator=g) > .5,
                torch.randn(B, W, 6, generator=g), torch.rand(B, W, generator=g) > .3, torch.randn(B, W, 4, generator=g))

    def test_output_shape(self):
        for kw in ({}, {"temporal_layers": 5, "d_model": 192}, {"soft_ball_gate": True}):
            self.assertEqual(ActionHead(**kw)(*self._batch()).shape, (2, 75, 3))

    def test_hard_gate_ignores_frames_without_ball(self):
        m = ActionHead().eval(); pf, pm, bf, bm, pt = self._batch(); bm[:] = False
        with torch.no_grad():
            a = m(pf, pm, bf, bm, pt); b = m(torch.randn_like(pf), pm, torch.randn_like(bf), bm, pt)
        self.assertTrue(torch.allclose(a, b))

    def test_checkpoint_roundtrip_keeps_schema_and_arch(self):
        arch = dict(temporal_layers=4, d_model=64, soft_ball_gate=True); m = ActionHead(**arch)
        with tempfile.TemporaryDirectory() as td:
            torch.save({"model": m.state_dict(), "schema_version": D.SCHEMA_VERSION, "arch": arch}, Path(td) / "c.pt")
            ck = torch.load(Path(td) / "c.pt", weights_only=False)
        self.assertEqual(ck["schema_version"], D.SCHEMA_VERSION)
        ActionHead(**ck["arch"]).load_state_dict(ck["model"])

    def test_arch_mismatch_is_detected(self):
        with self.assertRaises(RuntimeError):
            ActionHead().load_state_dict(ActionHead(d_model=64).state_dict())


class Inference(unittest.TestCase):
    def _game(self, F, support=None):
        return D.Game("g", D.build_features(**toy_source(F, support)), [], None, F)

    def test_video_shorter_than_window(self):
        p = D.frame_probs(ActionHead(), self._game(40), "cpu", window=75)
        self.assertEqual(p.shape, (40, 3)); self.assertTrue(np.isfinite(p).all())

    def test_every_frame_covered_when_length_not_multiple_of_stride(self):
        torch.manual_seed(0)
        p = D.frame_probs(ActionHead(soft_ball_gate=True), self._game(203), "cpu", window=75, stride=25)
        self.assertEqual(p.shape, (203, 3)); self.assertTrue((p > 0).all()); self.assertTrue((p <= 1).all())

    def test_unsupported_frames_output_zero(self):
        sup = np.r_[np.ones(100, bool), np.zeros(100, bool)]
        p = D.frame_probs(ActionHead(), self._game(200, sup), "cpu")
        self.assertFalse(p[130:].any()); self.assertTrue(p[:100].any())

    def test_window_dataset_shapes_and_mask_consistency(self):
        g = self._game(300); g.events = [(100, 0), (200, 1)]; g.targets = np.zeros((300, 3), np.float32)
        ds = D.WindowDataset([g], window=75, augment=True)
        for i in range(len(ds)):
            b = ds[i]
            self.assertEqual(tuple(b["player_feat"].shape), (75, 24, 9)); self.assertEqual(tuple(b["target"].shape), (75, 3))
            self.assertFalse(b["player_feat"][~b["player_mask"]].any())


class Calibration(unittest.TestCase):
    C = np.array([0.0, 60.0, -15.0]); pp = np.array([640.0, 360.0])

    def _P(self, pan=0.1, tilt=1.25, f=1500.0):
        return RC.P_from(self.C, pan, tilt, 0.0, f, self.pp)

    def test_homography_roundtrip(self):
        P = self._P(); g = np.array([[0.0, 0.0], [10.0, -5.0], [-20.0, 12.0]])
        q = np.c_[g, np.zeros(3), np.ones(3)] @ P.T; img = q[:, :2] / q[:, 2:3]
        self.assertTrue(np.allclose(RC.project_ground(RC.H_from_P(P), img), g, atol=1e-6))

    def test_ptz_fit_recovers_camera(self):
        P = self._P(); kw = np.array([[x, y, 0.0] for x in (-20, 0, 20) for y in (-15, 0, 15)])
        q = np.c_[kw, np.ones(9)] @ P.T; kxy = q[:, :2] / q[:, 2:3]
        feats = (kxy, kw, np.zeros((0, 4)), np.zeros((0, 2, 3)))
        t, r, _, _ = RC.fit_ptz(np.array([0.13, 1.22, np.log(1400.0)]), self.C, 0.0, self.pp, feats)
        self.assertLess(np.abs(r).max(), 0.05); self.assertAlmostEqual(np.exp(t[2]), 1500.0, delta=2.0)

    def test_marking_distance(self):
        d = RC.marking_distance(np.array([[0.0, 9.15], [0.0, 20.0], [20.0, 20.0], [500.0, 0.0]]))
        self.assertLess(d[0], 0.15); self.assertLess(d[1], 0.15)          # centre circle, halfway line
        self.assertGreater(d[2], 1.0); self.assertEqual(d[3], 1.5)        # open grass, off the map

    def test_shot_cut_detection(self):
        a = np.zeros(128); a[0] = 1; b = np.zeros(128); b[5] = 1
        self.assertEqual(list(RC.detect_cuts(np.array([a, a, b, b]))), [0, 0, 1, 1])

    def test_smoothing_does_not_bridge_long_gaps(self):
        fr = np.r_[np.arange(0, 20), np.arange(80, 100)]; th = np.tile([0.1, 1.2, 7.0], (40, 1))
        out, ok, exact = RC.smooth_track(fr, th, np.arange(100), max_gap=25)
        self.assertTrue(ok[:20].all() and ok[80:].all()); self.assertFalse(ok[20:80].any())
        self.assertTrue(exact[5]); self.assertTrue(np.allclose(out[10], [0.1, 1.2, 7.0]))

    def test_smoothing_interpolates_short_gaps(self):
        fr = np.r_[np.arange(0, 20), np.arange(30, 50)]; th = np.c_[fr * 0.01, np.ones(40), np.full(40, 7.0)]
        out, ok, exact = RC.smooth_track(fr, th, np.arange(50), max_gap=25)
        self.assertTrue(ok.all()); self.assertFalse(exact[25]); self.assertAlmostEqual(out[25, 0], 0.25, places=3)

    def test_static_graphics_removed(self):
        n = 100; rng = np.random.default_rng(0)
        pts = np.concatenate([np.r_[[[50.0, 50.0]], rng.uniform(100, 1200, (5, 2))] for _ in range(n)])
        lo, kept = RC.drop_static(np.arange(0, 6 * n + 1, 6), pts)
        self.assertFalse(((kept[:, 0] == 50) & (kept[:, 1] == 50)).any()); self.assertEqual(lo[-1], len(kept))


class CloseupGate(unittest.TestCase):
    def test_closeup_without_own_features_is_dropped(self):
        from kicksight.calibration import closeup_gate as G
        M = 100
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tracks.csv"
            rows = ["frame,class_id,y1,y2"] + [f"{f},2,0,{200 if 40 <= f < 80 else 60}" for f in range(M)]
            p.write_text(chr(10).join(rows))
            close = G.closeup_mask(p, M)
        self.assertTrue(close[45:75].all()); self.assertFalse(close[:30].any())
        calib = {"frames": np.arange(0, M, 5), "fit_nfeat": np.where(np.arange(0, M, 5) < 60, 20, 0), "fit_acc": np.ones(M // 5, bool)}
        nf = G.own_features(calib, M, 0)
        self.assertEqual(nf[51], 20); self.assertEqual(nf[70], 0)
        drop = close & (nf < 8)
        self.assertFalse(drop[45:57].any()); self.assertTrue(drop[63:75].all())   # close-up kept while it has its own fit


if __name__ == "__main__":
    unittest.main()
