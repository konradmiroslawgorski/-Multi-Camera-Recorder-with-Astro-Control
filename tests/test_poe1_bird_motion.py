import csv
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from mcrwac.analysis.poe1_bird_motion import (
    DEFAULT_REGIONS,
    MotionMetrics,
    ROOF_CORNER_REFERENCE,
    ROOF_TEMPLATE_BEFORE,
    ROOF_TEMPLATE_FILE,
    RoofCornerTracker,
    DEFAULT_MERGE_GAP_SECONDS,
    analyze_video,
    build_daily_motion_result,
    classify_candidate,
    default_clips_dir,
    elapsed_time_label,
    find_clean_ranges,
    overlaps_twilight_or_night,
    recording_start,
    group_motion_candidates,
    merge_candidate_intervals,
    measure_background_changes,
    measure_difference,
)


class Poe1BirdMotionTests(unittest.TestCase):
    def test_default_region_matches_the_orange_marked_rectangle(self) -> None:
        self.assertEqual(
            DEFAULT_REGIONS,
            (
                (
                    "orange",
                    ((1681, 359), (2219, 359), (2219, 1397), (1681, 1397)),
                ),
            ),
        )

    def test_identical_frames_have_no_change(self) -> None:
        frame = np.full((40, 50), 100, dtype=np.uint8)

        metrics = measure_difference(frame, frame)

        self.assertEqual(metrics.mean_abs_difference, 0)
        self.assertEqual(metrics.changed_pixels, (0, 0, 0))
        self.assertEqual(metrics.largest_component, 0)

    def test_local_object_is_measured_by_area_and_component(self) -> None:
        previous = np.full((40, 50), 100, dtype=np.uint8)
        current = previous.copy()
        current[10:20, 12:24] = 180

        metrics = measure_difference(previous, current)

        self.assertGreater(metrics.mean_abs_difference, 0)
        self.assertGreater(metrics.changed_pixels[0], 0)
        self.assertGreaterEqual(
            metrics.changed_pixels[0], metrics.changed_pixels[1]
        )
        self.assertGreaterEqual(
            metrics.changed_pixels[1], metrics.changed_pixels[2]
        )
        self.assertGreater(metrics.largest_component, 50)
        self.assertGreater(metrics.largest_component_width, 0)
        self.assertGreater(metrics.largest_component_height, 0)

    def test_mask_excludes_motion_outside_polygon(self) -> None:
        previous = np.full((40, 50), 100, dtype=np.uint8)
        current = previous.copy()
        current[10:20, 35:45] = 220
        mask = np.zeros_like(previous)
        mask[5:30, 5:30] = 255

        metrics = measure_difference(previous, current, mask=mask)

        self.assertEqual(metrics.mean_abs_difference, 0)
        self.assertEqual(metrics.changed_pixels, (0, 0, 0))
        self.assertEqual(metrics.largest_component, 0)

    def test_background_metrics_count_elongated_changes_outside_rois(self) -> None:
        previous = np.zeros((100, 100, 3), dtype=np.uint8)
        current = previous.copy()
        cv2.line(current, (20, 20), (20, 39), (255, 255, 255), 1)
        cv2.line(current, (30, 60), (49, 60), (255, 255, 255), 1)
        cv2.rectangle(current, (70, 70), (79, 79), (255, 255, 255), -1)
        cv2.line(current, (5, 10), (5, 30), (255, 255, 255), 1)
        background_mask = np.full((100, 100), 255, dtype=np.uint8)
        background_mask[:, :10] = 0

        metrics = measure_background_changes(
            previous, current, background_mask
        )

        self.assertGreater(metrics.changed_pixels, 0)
        self.assertEqual(metrics.elongated_component_count, 2)
        self.assertGreater(metrics.elongated_pixels, 0)
        self.assertGreater(metrics.elongated_fraction, 0)
        self.assertLess(metrics.elongated_fraction, 1)

    def test_rejects_mismatched_frames(self) -> None:
        with self.assertRaises(ValueError):
            measure_difference(
                np.zeros((10, 10), dtype=np.uint8),
                np.zeros((11, 10), dtype=np.uint8),
            )

    def test_groups_nearby_candidate_frames_and_ignores_small_changes(self) -> None:
        small = MotionMetrics(1.0, (20, 10, 2), 50)
        candidate = MotionMetrics(2.0, (300, 240, 150), 220)
        intervals = group_motion_candidates(
            [(0.4, small), (0.8, candidate), (1.0, candidate), (1.6, candidate)],
            lag=3,
            min_component_px=100,
            merge_gap_seconds=0.25,
        )

        self.assertEqual(len(intervals), 2)
        self.assertEqual(intervals[0]["start_seconds"], 0.8)
        self.assertEqual(intervals[0]["end_seconds"], 1.0)
        self.assertEqual(intervals[0]["sample_count"], 2)
        self.assertEqual(intervals[1]["peak_component_px"], 220)

    def test_candidate_grouping_rejects_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            group_motion_candidates(
                [],
                lag=1,
                min_component_px=1,
                merge_gap_seconds=-0.25,
            )

    def test_candidate_grouping_uses_elapsed_time_not_nominal_frame_rate(self) -> None:
        candidate = MotionMetrics(2.0, (300, 240, 150), 220)
        intervals = group_motion_candidates(
            [(10.0, candidate), (10.08, candidate), (10.40, candidate)],
            lag=3,
            min_component_px=100,
            merge_gap_seconds=0.25,
        )

        self.assertEqual(len(intervals), 2)
        self.assertEqual(intervals[0]["end_seconds"], 10.08)
        self.assertEqual(intervals[1]["start_seconds"], 10.40)

    def test_candidate_classification_rejects_large_flicker_area(self) -> None:
        decision, reason, coherent_fraction = classify_candidate(
            {"peak_changed_gt20_px": 2514, "peak_component_px": 211}
        )

        self.assertEqual(decision, "rejected")
        self.assertIn("coherent area < 35%", reason)
        self.assertAlmostEqual(coherent_fraction, 211 / 2514)

    def test_candidate_classification_accepts_compact_bird_motion(self) -> None:
        decision, reason, coherent_fraction = classify_candidate(
            {"peak_changed_gt20_px": 671, "peak_component_px": 286}
        )

        self.assertEqual(decision, "interesting")
        self.assertEqual(reason, "within acceptance thresholds")
        self.assertAlmostEqual(coherent_fraction, 286 / 671)

    def test_candidate_classification_rejects_camera_perch_by_area_rule(self) -> None:
        decision, reason, coherent_fraction = classify_candidate(
            {"peak_changed_gt20_px": 30103, "peak_component_px": 25449}
        )

        self.assertEqual(decision, "rejected")
        self.assertEqual(reason, "changed pixels > 5000")
        self.assertGreater(coherent_fraction, 0.8)

    def test_merges_overlapping_lag_results_but_keeps_separate_events(self) -> None:
        intervals = [
            {
                "lag_frames": 1,
                "start_seconds": 2.0,
                "end_seconds": 2.5,
                "sample_count": 4,
                "peak_seconds": 2.2,
                "peak_component_px": 120,
            },
            {
                "lag_frames": 3,
                "start_seconds": 2.1,
                "end_seconds": 2.7,
                "sample_count": 5,
                "peak_seconds": 2.4,
                "peak_component_px": 180,
            },
            {
                "lag_frames": 1,
                "start_seconds": 5.0,
                "end_seconds": 5.2,
                "sample_count": 2,
                "peak_seconds": 5.1,
                "peak_component_px": 200,
            },
        ]

        merged = merge_candidate_intervals(intervals, merge_gap_seconds=0.25)

        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["start_seconds"], 2.0)
        self.assertEqual(merged[0]["end_seconds"], 2.7)
        self.assertEqual(merged[0]["peak_seconds"], 2.4)
        self.assertEqual(merged[0]["sample_count"], 9)

    def test_merges_groups_through_three_second_tail_and_next_gap(self) -> None:
        intervals = [
            {
                "lag_frames": 1,
                "start_seconds": start,
                "end_seconds": end,
                "sample_count": 1,
                "peak_seconds": start,
                "peak_component_px": 200,
            }
            for start, end in [
                (1, 4),
                (9, 13),
                (19, 21),
                (29, 29),
                (37, 37),
                (43, 43),
            ]
        ]

        merged = merge_candidate_intervals(intervals, merge_gap_seconds=6.0)

        self.assertEqual(len(merged), 3)
        self.assertEqual(
            [(event["start_seconds"], event["end_seconds"]) for event in merged],
            [(1, 21), (29, 29), (37, 43)],
        )

    def test_elapsed_time_label_is_relative_mm_ss(self) -> None:
        self.assertEqual(elapsed_time_label(424.0), "07_04")
        self.assertEqual(elapsed_time_label(3599.9), "59_59")
        self.assertEqual(elapsed_time_label(3600.0), "60_00")

    def test_find_clean_ranges_dawn_transition(self) -> None:
        ranges = find_clean_ranges(lambda t: t < 637.0, 1800.0)

        self.assertEqual(len(ranges), 1)
        self.assertAlmostEqual(ranges[0][0], 637.0, delta=2.0)
        self.assertEqual(ranges[0][1], 1800.0)

    def test_find_clean_ranges_dusk_and_all_noisy(self) -> None:
        dusk = find_clean_ranges(lambda t: t > 905.0, 1800.0)
        self.assertEqual(len(dusk), 1)
        self.assertEqual(dusk[0][0], 0.0)
        self.assertAlmostEqual(dusk[0][1], 905.0, delta=2.0)
        self.assertEqual(find_clean_ranges(lambda t: True, 1800.0), [])
        self.assertEqual(
            find_clean_ranges(lambda t: False, 1800.0), [(0.0, 1800.0)]
        )

    def test_recording_start_parses_name_and_offset(self) -> None:
        self.assertEqual(
            recording_start(Path("/x/2026-10-27/05-22-27.mkv")),
            datetime(2026, 10, 27, 5, 22, 27),
        )
        self.assertEqual(
            recording_start(Path("/x/2026-10-27/13-22-28_25_25.mkv")),
            datetime(2026, 10, 27, 13, 47, 53),
        )
        self.assertIsNone(recording_start(Path("/x/other/05-22-27.mkv")))

    def test_daylight_only_recording_skips_noise_scan(self) -> None:
        sunrise = datetime(2026, 10, 27, 6, 25)
        sunset = datetime(2026, 10, 27, 16, 40)

        self.assertTrue(
            overlaps_twilight_or_night(
                datetime(2026, 10, 27, 5, 22), 1800, sunrise, sunset
            )
        )
        self.assertFalse(
            overlaps_twilight_or_night(
                datetime(2026, 10, 27, 11, 22), 1800, sunrise, sunset
            )
        )
        self.assertTrue(
            overlaps_twilight_or_night(
                datetime(2026, 10, 27, 15, 52), 1800, sunrise, sunset
            )
        )

    def test_default_clips_dir_is_separate_sikorki_folder(self) -> None:
        self.assertEqual(
            default_clips_dir(
                Path("/rec/POE1/2026-10-28/05-24-15.mkv"), Path("/tmp/x.csv")
            ),
            Path("/opt/cameras/recordings/analysis/2026-10-28/POE1_sikorki"),
        )

    def test_full_scan_checks_each_region_without_writing_media_outputs(self) -> None:
        fps, seconds = 10, 60
        regions = (
            ("red", ((20, 20), (70, 20), (70, 70), (20, 70))),
            ("yellow", ((80, 20), (130, 20), (130, 70), (80, 70))),
            ("green", ((20, 75), (70, 75), (70, 98), (20, 98))),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "2026-10-28" / "05-00-00.mkv"
            video.parent.mkdir()
            avi = root / "src.avi"
            writer = cv2.VideoWriter(
                str(avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 100)
            )
            for index in range(fps * seconds):
                frame = np.full((100, 160, 3), 60, dtype=np.uint8)
                second = index // fps
                if 10 <= second < 12:
                    frame[30:50, 30:50] = 220
                elif 20 <= second < 22:
                    frame[30:50, 90:110] = 220
                elif 40 <= second < 42:
                    frame[78:96, 30:50] = 220
                writer.write(frame)
            writer.release()
            video.write_bytes(avi.read_bytes())
            output_dir = root / "analysis"

            analyze_video(
                video,
                output_dir / "motion.csv",
                regions,
                min_component_px=150,
                noise_filter=False,
            )

            with (output_dir / "motion_events.csv").open(
                newline=""
            ) as events_file:
                decisions = list(csv.DictReader(events_file))
            self.assertTrue(decisions)
            self.assertEqual(
                {event["region"] for event in decisions},
                {"red", "yellow", "green"},
            )
            self.assertTrue(
                all(event["decision"] == "interesting" for event in decisions)
            )
            self.assertTrue(
                all(
                    event["peak_component_width_px"]
                    and event["peak_component_height_px"]
                    and event["background_elongated_component_count"]
                    is not None
                    for event in decisions
                )
            )
            self.assertTrue(
                all(
                    not event["clip_file"] and not event["visualization_file"]
                    for event in decisions
                )
            )
            with (output_dir / "motion.csv").open(
                newline=""
            ) as measurement_file:
                measurements = list(csv.reader(measurement_file))
            self.assertEqual(len(measurements), fps * seconds + 1)
            headers = measurements[0]
            self.assertTrue(
                any(header.startswith("red_lag1_") for header in headers)
            )
            self.assertTrue(
                any(header.startswith("yellow_lag1_") for header in headers)
            )
            self.assertTrue(
                any(header.startswith("green_lag1_") for header in headers)
            )
            self.assertFalse(
                any(
                    path.suffix.lower() in {".jpg", ".mkv"}
                    for path in output_dir.rglob("*")
                )
            )

    def test_daily_result_uses_only_interesting_grouped_intervals(self) -> None:
        fps, seconds = 10, 20
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            day_name = "2026-10-28"
            camera_dir = root / "recordings"
            recording_dir = camera_dir / day_name
            recording_dir.mkdir(parents=True)
            source_avi = root / "source.avi"
            writer = cv2.VideoWriter(
                str(source_avi),
                cv2.VideoWriter_fourcc(*"MJPG"),
                fps,
                (160, 100),
            )
            for index in range(fps * seconds):
                writer.write(np.full((100, 160, 3), index % 255, np.uint8))
            writer.release()
            source = recording_dir / "05-00-00.mkv"
            source.write_bytes(source_avi.read_bytes())

            analysis_dir = root / "analysis" / day_name / "POE1_sikorki"
            analysis_dir.mkdir(parents=True)
            with (analysis_dir / "05-00-00_motion_events.csv").open(
                "w", newline="", encoding="utf-8"
            ) as events_file:
                writer = csv.DictWriter(
                    events_file,
                    fieldnames=[
                        "recording",
                        "decision",
                        "lag_frames",
                        "start_seconds",
                        "end_seconds",
                        "sample_count",
                        "peak_seconds",
                        "peak_component_px",
                        "background_changed_gt20_px",
                        "background_elongated_component_count",
                    ],
                )
                writer.writeheader()
                for (
                    start,
                    end,
                    decision,
                    peak_component_px,
                    background_changed,
                    elongated_components,
                ) in [
                    (2, 3, "interesting", 200, 1200, 5),
                    (5, 5, "interesting", 300, 4000, 4),
                    (15, 15, "interesting", 400, 300, 2),
                    (18, 19, "rejected", 500, 6000, 12),
                ]:
                    writer.writerow(
                        {
                            "recording": source.name,
                            "decision": decision,
                            "lag_frames": 1,
                            "start_seconds": start,
                            "end_seconds": end,
                            "sample_count": 1,
                            "peak_seconds": start,
                            "peak_component_px": peak_component_px,
                            "background_changed_gt20_px": background_changed,
                            "background_elongated_component_count": (
                                elongated_components
                            ),
                        }
                    )

            result = build_daily_motion_result(camera_dir, analysis_dir)

            self.assertEqual(
                result, analysis_dir / "result_2026_10_28.mkv"
            )
            self.assertEqual(result.stat().st_mode & 0o777, 0o664)
            capture = cv2.VideoCapture(str(result))
            self.assertTrue(capture.isOpened())
            duration = (
                capture.get(cv2.CAP_PROP_FRAME_COUNT)
                / capture.get(cv2.CAP_PROP_FPS)
            )
            self.assertAlmostEqual(duration, 11.0, delta=0.25)
            has_opad, first_frame = capture.read()
            self.assertTrue(has_opad)
            white_text_pixels = np.count_nonzero(
                np.all(first_frame[10:80, 10:220] > 245, axis=2)
            )
            self.assertGreater(white_text_pixels, 0)
            for _ in range(180):
                has_dry_frame, dry_frame = capture.read()
            self.assertTrue(has_dry_frame)
            dry_white_pixels = np.count_nonzero(
                np.all(dry_frame[10:80, 10:220] > 245, axis=2)
            )
            self.assertEqual(dry_white_pixels, 0)
            self.assertEqual(
                {path.name for path in analysis_dir.glob("*.mkv")},
                {"result_2026_10_28.mkv"},
            )
            capture.release()

    def test_default_merge_gap(self) -> None:
        self.assertEqual(DEFAULT_MERGE_GAP_SECONDS, 3.0)


class RoofCornerTrackerTests(unittest.TestCase):
    def frame_with_corner(self, shift: tuple[int, int]) -> np.ndarray:
        template = cv2.imread(str(ROOF_TEMPLATE_FILE), cv2.IMREAD_GRAYSCALE)
        frame = np.full((1440, 2560), 120, dtype=np.uint8)
        left = ROOF_CORNER_REFERENCE[0] - ROOF_TEMPLATE_BEFORE + shift[0]
        top = ROOF_CORNER_REFERENCE[1] - ROOF_TEMPLATE_BEFORE + shift[1]
        size = template.shape[0]
        frame[top : top + size, left : left + size] = template
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    def test_follows_camera_shift_and_ignores_missing_corner(self) -> None:
        tracker = RoofCornerTracker(25.0)
        self.assertTrue(tracker.update(self.frame_with_corner((-5, 4))))
        self.assertEqual(tracker.shift, (-5, 4))
        self.assertFalse(tracker.update(self.frame_with_corner((-5, 4))))
        blank = np.full((1440, 2560, 3), 120, dtype=np.uint8)
        self.assertFalse(tracker.update(blank))
        self.assertEqual(tracker.shift, (-5, 4))


if __name__ == "__main__":
    unittest.main()
