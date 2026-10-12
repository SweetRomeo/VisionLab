from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import ANY,Mock,patch

from benchmarks.experiments.controlled_illumination_metadata import (
    ResolutionMetadata,
)
from benchmarks.experiments.controlled_illumination_pure_python_runner import (
    ControlledIlluminationPurePythonRunnerError,
    create_controlled_illumination_realtime_config,
    execute_pure_python_run,
    load_camera_control_profile,
    load_picamera2_control_profile,
    load_picamera2_control_verification_tolerances,
    run_cli,
    select_algorithm_configuration,
    validate_context_against_configuration,
    load_jetson_control_profile,
    Picamera2ControlVerificationTolerances,
)
from benchmarks.experiments.controlled_illumination_run_planner import (
    PlannedRun,
)
from benchmarks.experiments.controlled_illumination_runner_context import (
    ControlledIlluminationRunnerContext,
)
from benchmarks.experiments.controlled_illumination_quality_capture import (
    QualityCaptureConfig,
)

from benchmarks.experiments import (
    controlled_illumination_pure_python_runner
    as pure_python_runner,
)

from benchmarks.realtime.camera_controls import (
    CameraControlError,
    CameraControlRequest,
)

from benchmarks.realtime.picamera2_controls import (
    Picamera2ControlProfile,
    Picamera2ControlResult,
)

from benchmarks.realtime.jetson_controls import (
    JetsonControlProfile,
    JetsonControlResult,
)

from benchmarks.realtime.realtime_config import (
    RealtimeConfig,
)

RUNNER_MODULE = (
    "benchmarks.experiments."
    "controlled_illumination_pure_python_runner"
)

STARTED_AT = "2026-08-25T10:00:00Z"
FINISHED_AT = "2026-08-25T10:01:00Z"


class ControlledIlluminationPurePythonRunnerTests(
    unittest.TestCase
):
    def setUp(self) -> None:
        self.planned_run = PlannedRun(
            execution_order=1,
            experiment_id="experiment-test",
            run_id="experiment-test-run-0001",
            phase="constant_lux",
            platform="desktop",
            architecture="pure_python",
            algorithm="gamma_correction",
            resolution=ResolutionMetadata(
                width=640,
                height=480,
            ),
            trial_number=1,
            incidence_angle_degrees=0.0,
            target_illuminance_lux=50.0,
            source_output_setting=None,
            target_fps=30.0,
            frame_deadline_ms=1000.0 / 30.0,
        )

        self.context = (
            ControlledIlluminationRunnerContext(
                planned_run=self.planned_run,
                results_root=Path("results"),
                output_directory=(
                    Path("results")
                    / "desktop"
                    / "experiment-test"
                    / "experiment-test-run-0001"
                ),
            )
        )

        self.realtime_config = SimpleNamespace(
            target_fps=30.0,
            deadline_ms=1000.0 / 30.0,
            trial_count=5,
            warmup_frames=30,
            measured_frames=500,
        )

    def test_controlled_illumination_realtime_config_uses_experiment_values(
            self,
    ) -> None:
        base_config = RealtimeConfig(
            schema_version=1,
            target_fps=24.0,
            queue_capacity=4,
            warmup_frames=10,
            measured_frames=500,
            trial_count=5,
            drop_policy="latest_frame",
            deadline_multiplier=2.0,
            output_directory=Path(
                "benchmarks/results/realtime"
            ),
            frame_results_file=(
                "realtime_frame_results.csv"
            ),
            summary_file="execution_summary.json",
        )

        experiment_config = {
            "execution": {
                "target_fps": 30.0,
                "queue_capacity": 1,
                "warmup_frames": 30,
                "measured_frames": 60,
                "drop_policy": "latest_frame",
                "deadline_multiplier": 1.0,
            },
            "experiment_matrix": {
                "trial_count": 1,
            },
        }

        actual = (
            create_controlled_illumination_realtime_config(
                base_config,
                experiment_config,
            )
        )

        self.assertEqual(
            actual.target_fps,
            30.0,
        )
        self.assertEqual(
            actual.queue_capacity,
            1,
        )
        self.assertEqual(
            actual.warmup_frames,
            30,
        )
        self.assertEqual(
            actual.measured_frames,
            60,
        )
        self.assertEqual(
            actual.trial_count,
            1,
        )
        self.assertEqual(
            actual.drop_policy,
            "latest_frame",
        )
        self.assertEqual(
            actual.deadline_multiplier,
            1.0,
        )

        self.assertEqual(
            actual.output_directory,
            base_config.output_directory,
        )
        self.assertEqual(
            actual.frame_results_file,
            base_config.frame_results_file,
        )
        self.assertEqual(
            actual.summary_file,
            base_config.summary_file,
        )

    def test_algorithm_configuration_is_selected(
        self,
    ) -> None:
        algorithm_config = {
            "name": "gamma_correction",
            "parameters": {
                "gamma_value": 0.6,
            },
        }

        with patch(
            f"{RUNNER_MODULE}.load_algorithms",
            return_value=[
                {
                    "name": "original",
                    "parameters": {},
                },
                algorithm_config,
            ],
        ):
            selected = (
                select_algorithm_configuration(
                    {},
                    "gamma_correction",
                )
            )

        self.assertEqual(
            selected,
            algorithm_config,
        )

    def test_missing_algorithm_is_rejected(
        self,
    ) -> None:
        with patch(
            f"{RUNNER_MODULE}.load_algorithms",
            return_value=[
                {
                    "name": "original",
                    "parameters": {},
                },
            ],
        ):
            with self.assertRaises(
                ControlledIlluminationPurePythonRunnerError
            ):
                select_algorithm_configuration(
                    {},
                    "clahe",
                )

    def test_valid_context_matches_configuration(
        self,
    ) -> None:
        with patch(
            f"{RUNNER_MODULE}.load_resolutions",
            return_value=[
                (640, 480),
                (1280, 720),
            ],
        ):
            validate_context_against_configuration(
                self.context,
                {},
                self.realtime_config,
            )

    def test_unsupported_resolution_is_rejected(
        self,
    ) -> None:
        invalid_context = replace(
            self.context,
            planned_run=replace(
                self.planned_run,
                resolution=ResolutionMetadata(
                    width=1920,
                    height=1080,
                ),
            ),
        )

        with patch(
            f"{RUNNER_MODULE}.load_resolutions",
            return_value=[
                (640, 480),
            ],
        ):
            with self.assertRaises(
                ControlledIlluminationPurePythonRunnerError
            ):
                validate_context_against_configuration(
                    invalid_context,
                    {},
                    self.realtime_config,
                )

    def test_trial_number_is_validated(
        self,
    ) -> None:
        invalid_context = replace(
            self.context,
            planned_run=replace(
                self.planned_run,
                trial_number=6,
            ),
        )

        with patch(
            f"{RUNNER_MODULE}.load_resolutions",
            return_value=[
                (640, 480),
            ],
        ):
            with self.assertRaises(
                ControlledIlluminationPurePythonRunnerError
            ):
                validate_context_against_configuration(
                    invalid_context,
                    {},
                    self.realtime_config,
                )

    def test_target_fps_is_validated(
        self,
    ) -> None:
        invalid_context = replace(
            self.context,
            planned_run=replace(
                self.planned_run,
                target_fps=60.0,
                frame_deadline_ms=1000.0 / 60.0,
            ),
        )

        with patch(
            f"{RUNNER_MODULE}.load_resolutions",
            return_value=[
                (640, 480),
            ],
        ):
            with self.assertRaisesRegex(
                ControlledIlluminationPurePythonRunnerError,
                "target FPS",
            ):
                validate_context_against_configuration(
                    invalid_context,
                    {},
                    self.realtime_config,
                )

    def test_execute_writes_completed_artifacts(
            self,
    ) -> None:
        benchmark_config = {
            "test": "benchmark-config",
        }
        realtime_config = RealtimeConfig(
            schema_version=1,
            target_fps=24.0,
            queue_capacity=4,
            warmup_frames=10,
            measured_frames=500,
            trial_count=5,
            drop_policy="latest_frame",
            deadline_multiplier=2.0,
            output_directory=Path(
                "benchmarks/results/realtime"
            ),
            frame_results_file=(
                "realtime_frame_results.csv"
            ),
            summary_file="execution_summary.json",
        )
        algorithm_config = {
            "name": "gamma_correction",
            "parameters": {
                "gamma_value": 0.6,
            },
        }
        processor = object()
        frame_source = object()
        environment = {
            "VISIONLAB_INPUT_SOURCE": "camera",
            "VISIONLAB_CAMERA_INDEX": "2",
        }
        records = (object(),)
        expected_paths = (
            Path("realtime_frame_results.csv"),
            Path("execution_summary.json"),
        )

        timestamps = iter(
            [
                STARTED_AT,
                FINISHED_AT,
            ]
        )

        experiment_config = {
            "execution": {
                "target_fps": 30.0,
                "queue_capacity": 1,
                "warmup_frames": 30,
                "measured_frames": 60,
                "drop_policy": "latest_frame",
                "deadline_multiplier": 1.0,
            },
            "experiment_matrix": {
                "trial_count": 1,
            },
            "picamera2_control_verification": {
                "exposure_time_abs_tolerance_us": 50.0,
                "analogue_gain_abs_tolerance": 0.03,
                "colour_gain_abs_tolerance": 0.001,
            },
        }

        with (
            patch(
                f"{RUNNER_MODULE}."
                "load_runner_context_from_environment",
                return_value=self.context,
            ) as load_context,
            patch(
                f"{RUNNER_MODULE}."
                "load_benchmark_config",
                return_value=benchmark_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_realtime_config",
                return_value=realtime_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "validate_context_against_configuration",
            ),
            patch(
                f"{RUNNER_MODULE}."
                "select_algorithm_configuration",
                return_value=algorithm_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_frame_processor",
                return_value=processor,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_frame_source",
                return_value=frame_source,
            ) as create_source,
            patch(
                f"{RUNNER_MODULE}."
                "run_realtime_trial",
                return_value=records,
            ) as run_trial,
            patch(
                f"{RUNNER_MODULE}."
                "write_completed_run_artifacts_atomic",
                return_value=expected_paths,
            ) as write_artifacts,
            patch(
                f"{RUNNER_MODULE}."
                "write_quality_capture_artifacts_atomic",
            ) as write_quality_artifacts,
                        patch(
                f"{RUNNER_MODULE}."
                "load_experiment_config",
                return_value=experiment_config,
            ),
        ):
            actual_paths = execute_pure_python_run(
                environment,
                now_provider=lambda: next(
                    timestamps
                ),
            )

        self.assertEqual(
            actual_paths,
            expected_paths,
        )

        load_context.assert_called_once_with(
            environment,
            expected_architecture="pure_python",
        )

        create_source.assert_called_once_with(
            benchmark_config,
            width=640,
            height=480,
            fps=30.0,
            camera_controls=(),
            camera_controls_reporter=ANY,
            picamera2_control_profile=(
                Picamera2ControlProfile()
            ),
            picamera2_control_reporter=ANY,
            picamera2_capture_mode_reporter=ANY,
            picamera2_camera_model_reporter=ANY,
            picamera2_verification_tolerances=(
                Picamera2ControlVerificationTolerances(
                    exposure_time_abs_tolerance_us=50.0,
                    analogue_gain_abs_tolerance=0.03,
                    colour_gain_abs_tolerance=0.001,
                )
            ),
            jetson_control_profile=(
                JetsonControlProfile()
            ),
            jetson_control_reporter=ANY,
            jetson_capture_mode_reporter=ANY,
            environment=environment,
        )

        expected_runtime_config = replace(
            realtime_config,
            target_fps=30.0,
            queue_capacity=1,
            warmup_frames=30,
            measured_frames=60,
            trial_count=1,
            drop_policy="latest_frame",
            deadline_multiplier=1.0,
        )

        run_trial.assert_called_once_with(
            frame_source=frame_source,
            processor=processor,
            config=expected_runtime_config,
            architecture="pure_python",
            algorithm="gamma_correction",
            width=640,
            height=480,
            trial=1,
            frame_capture_callback=None,
            exclude_source_startup_delay=True,
        )

        write_artifacts.assert_called_once_with(
            self.context,
            records,
            started_at_utc=STARTED_AT,
            finished_at_utc=FINISHED_AT,
            warmup_frame_count=30,
            camera_controls={},
            camera_capture={},
        )

        write_quality_artifacts.assert_not_called()

    def test_execute_writes_jetson_capture_metadata_to_artifacts(
        self,
    ) -> None:
        benchmark_config = {
            "test": "benchmark-config",
        }

        realtime_config = SimpleNamespace(
            target_fps=30.0,
            warmup_frames=30,
            measured_frames=500,
        )

        algorithm_config = {
            "name": "gamma_correction",
            "parameters": {
                "gamma_value": 0.6,
            },
        }

        processor = object()
        frame_source = object()

        environment = {
            "VISIONLAB_INPUT_SOURCE": "camera",
            "VISIONLAB_CAMERA_INDEX": "2",
            "VISIONLAB_CAMERA_BACKEND": (
                "jetson_gstreamer"
            ),
        }

        records = (object(),)

        expected_paths = (
            Path("realtime_frame_results.csv"),
            Path("execution_summary.json"),
        )

        timestamps = iter(
            [
                STARTED_AT,
                FINISHED_AT,
            ]
        )

        def create_jetson_source(
                *args,
                **kwargs,
        ):
            control_reporter = kwargs[
                "jetson_control_reporter"
            ]

            control_reporter(
                (
                    JetsonControlResult(
                        name="gain",
                        control_name="gainrange",
                        requested_value=2.5,
                        applied=True,
                        effective_value=None,
                        verified=False,
                        matches_requested=None,
                    ),
                )
            )

            capture_mode_reporter = kwargs[
                "jetson_capture_mode_reporter"
            ]

            capture_mode_reporter(
                640,
                480,
                29.97,
            )

            return frame_source

        with (
            patch(
                f"{RUNNER_MODULE}."
                "load_runner_context_from_environment",
                return_value=self.context,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_benchmark_config",
                return_value=benchmark_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_realtime_config",
                return_value=realtime_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_controlled_illumination_realtime_config",
                return_value=realtime_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "validate_context_against_configuration",
            ),
            patch(
                f"{RUNNER_MODULE}."
                "select_algorithm_configuration",
                return_value=algorithm_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_frame_processor",
                return_value=processor,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_frame_source",
                side_effect=create_jetson_source,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "run_realtime_trial",
                return_value=records,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "write_completed_run_artifacts_atomic",
                return_value=expected_paths,
            ) as write_artifacts,
            patch(
                f"{RUNNER_MODULE}."
                "write_quality_capture_artifacts_atomic",
            ) as write_quality_artifacts,
        ):
            actual_paths = execute_pure_python_run(
                environment,
                now_provider=lambda: next(
                    timestamps
                ),
            )

        self.assertEqual(
            actual_paths,
            expected_paths,
        )

        write_artifacts.assert_called_once_with(
            self.context,
            records,
            started_at_utc=STARTED_AT,
            finished_at_utc=FINISHED_AT,
            warmup_frame_count=30,
            camera_controls={
                "gain": {
                    "backend": "jetson_gstreamer",
                    "control_name": "gainrange",
                    "requested": 2.5,
                    "effective": None,
                    "applied": True,
                    "verified": False,
                    "matches_requested": None,
                },
            },
            camera_capture={
                "backend": "jetson_gstreamer",
                "camera_index": 2,
                "camera_model": None,
                "requested_mode": {
                    "width": 640,
                    "height": 480,
                    "fps": 30.0,
                },
                "effective_mode": {
                    "width": 640,
                    "height": 480,
                    "fps": 29.97,
                },
            },
        )

        write_quality_artifacts.assert_not_called()

    def test_execute_writes_picamera2_controls_to_artifacts(
        self,
    ) -> None:
        benchmark_config = {
            "test": "benchmark-config",
        }
        realtime_config = SimpleNamespace(
            target_fps=30.0,
            warmup_frames=30,
            measured_frames=500,
        )
        algorithm_config = {
            "name": "gamma_correction",
            "parameters": {
                "gamma_value": 0.6,
            },
        }
        processor = object()
        frame_source = object()
        profile = Picamera2ControlProfile(
            ae_enable=False,
            exposure_time_us=10000,
        )

        control_result = Picamera2ControlResult(
            name="exposure_time_us",
            control_name="ExposureTime",
            requested_value=10000,
            applied=True,
            effective_value=10000,
            verified=True,
            matches_requested=True,
        )
        environment = {
            "VISIONLAB_INPUT_SOURCE": "camera",
            "VISIONLAB_CAMERA_INDEX": "2",
            "VISIONLAB_CAMERA_BACKEND": "picamera2",
        }
        records = (object(),)
        expected_paths = (
            Path("realtime_frame_results.csv"),
            Path("execution_summary.json"),
        )

        timestamps = iter(
            [
                STARTED_AT,
                FINISHED_AT,
            ]
        )

        def create_picamera2_source(
                *args,
                **kwargs,
        ):
            control_reporter = kwargs[
                "picamera2_control_reporter"
            ]

            control_reporter(
                (
                    control_result,
                )
            )

            capture_mode_reporter = kwargs[
                "picamera2_capture_mode_reporter"
            ]

            capture_mode_reporter(
                640,
                480,
                29.97,
            )

            camera_model_reporter = kwargs[
                "picamera2_camera_model_reporter"
            ]

            camera_model_reporter(
                "imx708"
            )

            return frame_source

    def test_cli_returns_failure_exit_code(
        self,
    ) -> None:
        captured_error = StringIO()

        with (
            patch(
                f"{RUNNER_MODULE}."
                "execute_pure_python_run",
                side_effect=RuntimeError(
                    "runner failure"
                ),
            ),
            redirect_stderr(captured_error),
        ):
            exit_code = run_cli()

        self.assertEqual(exit_code, 1)
        self.assertIn(
            "runner failure",
            captured_error.getvalue(),
        )

    def test_cli_reports_success(
        self,
    ) -> None:
        captured_output = StringIO()

        with (
            patch(
                f"{RUNNER_MODULE}."
                "execute_pure_python_run",
                return_value=(
                    Path("frames.csv"),
                    Path("summary.json"),
                ),
            ),
            redirect_stdout(captured_output),
        ):
            exit_code = run_cli()

        self.assertEqual(exit_code, 0)
        self.assertIn(
            "run completed",
            captured_output.getvalue(),
        )

    def test_video_input_is_default(
        self,
    ) -> None:
        benchmark_config = {
            "test": "benchmark-config",
        }
        video_path = Path(
            "benchmark_input.mp4"
        )
        frame_source = object()

        with (
            patch(
                f"{RUNNER_MODULE}."
                "resolve_video_path",
                return_value=video_path,
            ) as resolve_video,
            patch(
                f"{RUNNER_MODULE}."
                "iter_video_frames",
                return_value=frame_source,
            ) as iter_video,
        ):
            selected_source = (
                pure_python_runner
                .create_frame_source(
                    benchmark_config,
                    environment={},
                )
            )

        self.assertIs(
            selected_source,
            frame_source,
        )
        resolve_video.assert_called_once_with(
            benchmark_config
        )
        iter_video.assert_called_once_with(
            video_path
        )

    def test_unsupported_input_source_is_rejected(
        self,
    ) -> None:
        benchmark_config = {
            "test": "benchmark-config",
        }

        with (
            patch(
                f"{RUNNER_MODULE}."
                "resolve_video_path",
                return_value=Path(
                    "benchmark_input.mp4"
                ),
            ),
            patch(
                f"{RUNNER_MODULE}."
                "iter_video_frames",
                return_value=object(),
            ),
        ):
            with self.assertRaisesRegex(
                ControlledIlluminationPurePythonRunnerError,
                "Unsupported input source: usb",
            ):
                pure_python_runner.create_frame_source(
                    benchmark_config,
                    environment={
                        "VISIONLAB_INPUT_SOURCE": "usb",
                    },
                )

    def test_camera_input_uses_configured_index(
        self,
    ) -> None:
        benchmark_config = {
            "test": "benchmark-config",
        }
        frame_source = object()

        with (
            patch(
                f"{RUNNER_MODULE}."
                "iter_camera_frames",
                return_value=frame_source,
            ) as iter_camera,
            patch(
                f"{RUNNER_MODULE}."
                "resolve_video_path",
            ) as resolve_video,
            patch(
                f"{RUNNER_MODULE}."
                "iter_video_frames",
            ) as iter_video,
        ):
            selected_source = (
                pure_python_runner
                .create_frame_source(
                    benchmark_config,
                    width=640,
                    height=480,
                    fps=30.0,
                    environment={
                        "VISIONLAB_INPUT_SOURCE": (
                            "camera"
                        ),
                        "VISIONLAB_CAMERA_INDEX": "2",
                    },
                )
            )

        self.assertIs(
            selected_source,
            frame_source,
        )
        iter_camera.assert_called_once_with(
            2,
            width=640,
            height=480,
            fps=30.0,
            camera_controls=(),
            camera_controls_reporter=None,
        )
        resolve_video.assert_not_called()
        iter_video.assert_not_called()

    def test_camera_input_uses_opencv_backend_by_default(
            self,
    ) -> None:
        frame_source = object()

        with patch(
                f"{RUNNER_MODULE}."
                "iter_camera_frames",
                return_value=frame_source,
        ) as iter_camera:
            selected_source = (
                pure_python_runner.create_frame_source(
                    {},
                    width=640,
                    height=480,
                    fps=30.0,
                    environment={
                        "VISIONLAB_INPUT_SOURCE": "camera",
                        "VISIONLAB_CAMERA_INDEX": "0",
                    },
                )
            )

        self.assertIs(
            selected_source,
            frame_source,
        )

        iter_camera.assert_called_once_with(
            0,
            width=640,
            height=480,
            fps=30.0,
            camera_controls=(),
            camera_controls_reporter=None,
        )

    def test_unknown_camera_backend_is_rejected(
            self,
    ) -> None:
        with patch(
                f"{RUNNER_MODULE}."
                "iter_camera_frames",
        ) as iter_camera:
            with self.assertRaisesRegex(
                    ControlledIlluminationPurePythonRunnerError,
                    "Unsupported camera backend",
            ):
                pure_python_runner.create_frame_source(
                    {},
                    environment={
                        "VISIONLAB_INPUT_SOURCE": "camera",
                        "VISIONLAB_CAMERA_INDEX": "0",
                        "VISIONLAB_CAMERA_BACKEND": (
                            "unknown-backend"
                        ),
                    },
                )

        iter_camera.assert_not_called()

    def test_picamera2_backend_uses_picamera2_frame_source(
            self,
    ) -> None:
        frame_source = object()

        profile = Picamera2ControlProfile(
            ae_enable=False,
            exposure_time_us=10000,
        )

        control_reporter = Mock()
        capture_mode_reporter = Mock()
        camera_model_reporter = Mock()

        with (
            patch(
                f"{RUNNER_MODULE}."
                "iter_picamera2_frames",
                return_value=frame_source,
            ) as iter_picamera2,
            patch(
                f"{RUNNER_MODULE}."
                "iter_camera_frames",
            ) as iter_camera,
        ):
            selected_source = (
                pure_python_runner.create_frame_source(
                    {},
                    width=1280,
                    height=720,
                    fps=30.0,
                    picamera2_control_profile=profile,
                    picamera2_control_reporter=(
                        control_reporter
                    ),
                    picamera2_capture_mode_reporter=(
                        capture_mode_reporter
                    ),
                    picamera2_camera_model_reporter=(
                        camera_model_reporter
                    ),
                    environment={
                        "VISIONLAB_INPUT_SOURCE": "camera",
                        "VISIONLAB_CAMERA_INDEX": "0",
                        "VISIONLAB_CAMERA_BACKEND": (
                            "picamera2"
                        ),
                    },
                    
                )
            )

        self.assertIs(
            selected_source,
            frame_source,
        )

        iter_picamera2.assert_called_once_with(
            0,
            width=1280,
            height=720,
            fps=30.0,
            control_profile=profile,
            control_reporter=control_reporter,
            capture_mode_reporter=(
                capture_mode_reporter
            ),
            camera_model_reporter=(
                camera_model_reporter
            ),
            exposure_time_abs_tolerance_us=0.0,
            analogue_gain_abs_tolerance=0.0,
            colour_gain_abs_tolerance=0.0,
        )

        iter_camera.assert_not_called()

    def test_picamera2_backend_requires_capture_mode(
            self,
    ) -> None:
        with patch(
                f"{RUNNER_MODULE}."
                "iter_picamera2_frames",
        ) as iter_picamera2:
            with self.assertRaisesRegex(
                    ControlledIlluminationPurePythonRunnerError,
                    "requires width, height, and fps",
            ):
                pure_python_runner.create_frame_source(
                    {},
                    environment={
                        "VISIONLAB_INPUT_SOURCE": "camera",
                        "VISIONLAB_CAMERA_INDEX": "0",
                        "VISIONLAB_CAMERA_BACKEND": (
                            "picamera2"
                        ),
                    },
                )

        iter_picamera2.assert_not_called()

    def test_jetson_backend_uses_gstreamer_frame_source(
        self,
    ) -> None:
        frame_source = object()
        capture_mode_reporter = Mock()
        profile = JetsonControlProfile(
            ae_lock=True,
            exposure_time_ns=5_000_000,
        )

        with (
            patch(
                f"{RUNNER_MODULE}."
                "iter_jetson_gstreamer_frames",
                return_value=frame_source,
            ) as iter_jetson,
            patch(
                f"{RUNNER_MODULE}."
                "iter_camera_frames",
            ) as iter_camera,
            patch(
                f"{RUNNER_MODULE}."
                "iter_picamera2_frames",
            ) as iter_picamera2,
        ):
            selected_source = (
                pure_python_runner.create_frame_source(
                    {},
                    width=1280,
                    height=720,
                    fps=30.0,
                    jetson_control_profile=profile,
                    jetson_capture_mode_reporter=(
                        capture_mode_reporter
                    ),
                    environment={
                        "VISIONLAB_INPUT_SOURCE": "camera",
                        "VISIONLAB_CAMERA_INDEX": "1",
                        "VISIONLAB_CAMERA_BACKEND": (
                            "jetson_gstreamer"
                        ),
                    },
                )
            )

        self.assertIs(
            selected_source,
            frame_source,
        )

        iter_jetson.assert_called_once_with(
            1,
            width=1280,
            height=720,
            fps=30.0,
            control_profile=profile,
            control_reporter=ANY,
            capture_mode_reporter=(
                capture_mode_reporter
            ),
        )

        iter_camera.assert_not_called()
        iter_picamera2.assert_not_called()

    def test_jetson_backend_requires_capture_mode(
        self,
    ) -> None:
        with patch(
            f"{RUNNER_MODULE}."
            "iter_jetson_gstreamer_frames",
        ) as iter_jetson:
            with self.assertRaisesRegex(
                ControlledIlluminationPurePythonRunnerError,
                "requires width, height, and fps",
            ):
                pure_python_runner.create_frame_source(
                    {},
                    environment={
                        "VISIONLAB_INPUT_SOURCE": "camera",
                        "VISIONLAB_CAMERA_INDEX": "0",
                        "VISIONLAB_CAMERA_BACKEND": (
                            "jetson_gstreamer"
                        ),
                    },
                )

        iter_jetson.assert_not_called()

    def test_invalid_camera_index_configuration_is_rejected(
        self,
    ) -> None:
        invalid_indices = (
            None,
            "",
            "-1",
            "1.5",
            "camera-zero",
        )

        for invalid_index in invalid_indices:
            with self.subTest(
                camera_index=invalid_index
            ):
                environment = {
                    "VISIONLAB_INPUT_SOURCE": (
                        "camera"
                    ),
                }

                if invalid_index is not None:
                    environment[
                        "VISIONLAB_CAMERA_INDEX"
                    ] = invalid_index

                with patch(
                    f"{RUNNER_MODULE}."
                    "iter_camera_frames",
                ) as iter_camera:
                    with self.assertRaisesRegex(
                        ControlledIlluminationPurePythonRunnerError,
                        (
                            "VISIONLAB_CAMERA_INDEX "
                            "must be a non-negative "
                            "integer"
                        ),
                    ):
                        (
                            pure_python_runner
                            .create_frame_source(
                                {},
                                environment=environment,
                            )
                        )

                iter_camera.assert_not_called()

    def test_failed_camera_run_does_not_write_artifacts(
        self,
    ) -> None:
        environment = {
            "VISIONLAB_INPUT_SOURCE": "camera",
            "VISIONLAB_CAMERA_INDEX": "0",
        }
        realtime_config = SimpleNamespace(
            target_fps=30.0,
            warmup_frames=30,
            measured_frames=500,
        )

        with (
            patch(
                f"{RUNNER_MODULE}."
                "load_runner_context_from_environment",
                return_value=self.context,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_benchmark_config",
                return_value={},
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_realtime_config",
                return_value=realtime_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_controlled_illumination_realtime_config",
                return_value=realtime_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "validate_context_against_configuration",
            ),
            patch(
                f"{RUNNER_MODULE}."
                "select_algorithm_configuration",
                return_value={},
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_frame_processor",
                return_value=object(),
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_frame_source",
                return_value=object(),
            ),
            patch(
                f"{RUNNER_MODULE}."
                "run_realtime_trial",
                side_effect=RuntimeError(
                    "Camera 0 could not be opened."
                ),
            ),
            patch(
                f"{RUNNER_MODULE}."
                "write_completed_run_artifacts_atomic",
            ) as write_artifacts,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "Camera 0 could not be opened",
            ):
                execute_pure_python_run(
                    environment,
                    now_provider=lambda: STARTED_AT,
                )

        write_artifacts.assert_not_called()

    def test_enabled_quality_capture_is_passed_to_realtime_trial(
            self,
    ) -> None:
        benchmark_config = {
            "test": "benchmark-config",
        }

        realtime_config = SimpleNamespace(
            target_fps=30.0,
            warmup_frames=30,
            measured_frames=500,
        )

        quality_config = QualityCaptureConfig(
            enabled=True,
            measured_frame_indices=(
                0,
                124,
                249,
                374,
                499,
            ),
            image_format="png",
        )

        quality_samples = (
            object(),
            object(),
        )

        quality_buffer = SimpleNamespace(
            capture=Mock(),
            missing_indices=(),
            samples=quality_samples,
        )

        processor = object()
        frame_source = object()
        records = (object(),)

        expected_paths = (
            Path("realtime_frame_results.csv"),
            Path("execution_summary.json"),
        )

        timestamps = iter(
            [
                STARTED_AT,
                FINISHED_AT,
            ]
        )

        with (
            patch(
                f"{RUNNER_MODULE}."
                "load_runner_context_from_environment",
                return_value=self.context,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_benchmark_config",
                return_value=benchmark_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_realtime_config",
                return_value=realtime_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_controlled_illumination_realtime_config",
                return_value=realtime_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_experiment_config",
                return_value={
                    "quality_capture": {}
                },
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_quality_capture_config",
                return_value=quality_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "QualityCaptureBuffer",
                return_value=quality_buffer,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "validate_context_against_configuration",
            ),
            patch(
                f"{RUNNER_MODULE}."
                "select_algorithm_configuration",
                return_value={
                    "name": "gamma_correction",
                    "parameters": {},
                },
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_frame_processor",
                return_value=processor,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_frame_source",
                return_value=frame_source,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "run_realtime_trial",
                return_value=records,
            ) as run_trial,
            patch(
                f"{RUNNER_MODULE}."
                "write_completed_run_artifacts_atomic",
                return_value=expected_paths,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "write_quality_capture_artifacts_atomic",
                return_value=(
                        Path("quality_samples"),
                        Path("quality_samples_manifest.json"),
                ),
            ) as write_quality_artifacts,
        ):
            execute_pure_python_run(
                {},
                now_provider=lambda: next(
                    timestamps
                ),
            )

        write_quality_artifacts.assert_called_once_with(
            output_directory=(
                self.context.output_directory
            ),
            experiment_id=(
                self.context.experiment_id
            ),
            run_id=self.context.run_id,
            algorithm="gamma_correction",
            width=640,
            height=480,
            config=quality_config,
            samples=quality_samples,
        )

        run_trial.assert_called_once_with(
            frame_source=frame_source,
            processor=processor,
            config=realtime_config,
            architecture="pure_python",
            algorithm="gamma_correction",
            width=640,
            height=480,
            trial=1,
            frame_capture_callback=(
                quality_buffer.capture
            ),
            exclude_source_startup_delay=False,
        )

    def test_missing_quality_sample_fails_run(
            self,
    ) -> None:
        realtime_config = SimpleNamespace(
            target_fps=30.0,
            warmup_frames=30,
            measured_frames=500,
        )

        quality_config = QualityCaptureConfig(
            enabled=True,
            measured_frame_indices=(
                0,
                499,
            ),
            image_format="png",
        )

        quality_buffer = SimpleNamespace(
            capture=Mock(),
            missing_indices=(499,),
        )

        with (
            patch(
                f"{RUNNER_MODULE}."
                "load_runner_context_from_environment",
                return_value=self.context,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_benchmark_config",
                return_value={},
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_realtime_config",
                return_value=realtime_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_controlled_illumination_realtime_config",
                return_value=realtime_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_experiment_config",
                return_value={},
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_quality_capture_config",
                return_value=quality_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "QualityCaptureBuffer",
                return_value=quality_buffer,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "validate_context_against_configuration",
            ),
            patch(
                f"{RUNNER_MODULE}."
                "select_algorithm_configuration",
                return_value={},
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_frame_processor",
                return_value=object(),
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_frame_source",
                return_value=object(),
            ),
            patch(
                f"{RUNNER_MODULE}."
                "run_realtime_trial",
                return_value=(object(),),
            ),
            patch(
                f"{RUNNER_MODULE}."
                "write_completed_run_artifacts_atomic",
            ) as write_artifacts,
        ):
            with self.assertRaisesRegex(
                    ControlledIlluminationPurePythonRunnerError,
                    "Missing measured frame indices",
            ):
                execute_pure_python_run(
                    {},
                    now_provider=lambda: STARTED_AT,
                )

        write_artifacts.assert_not_called()

    def test_completed_artifact_failure_cleans_quality_artifacts(
            self,
    ) -> None:
        environment = {
            "VISIONLAB_INPUT_SOURCE": "camera",
            "VISIONLAB_CAMERA_INDEX": "0",
        }

        realtime_config = SimpleNamespace(
            target_fps=30.0,
            warmup_frames=0,
            measured_frames=500,
        )

        quality_config = QualityCaptureConfig(
            enabled=True,
            measured_frame_indices=(0,),
            image_format="png",
        )

        quality_samples = (
            object(),
        )

        quality_buffer = SimpleNamespace(
            capture=Mock(),
            missing_indices=(),
            samples=quality_samples,
        )

        algorithm_config = {
            "name": "gamma_correction",
            "parameters": {
                "gamma_value": 0.6,
            },
        }

        processor = object()
        frame_source = object()

        timestamps = iter(
            (
                STARTED_AT,
                FINISHED_AT,
            )
        )

        with (
            patch(
                f"{RUNNER_MODULE}."
                "load_runner_context_from_environment",
                return_value=self.context,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_benchmark_config",
                return_value={},
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_realtime_config",
                return_value=realtime_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_controlled_illumination_realtime_config",
                return_value=realtime_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_experiment_config",
                return_value={},
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_quality_capture_config",
                return_value=quality_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "QualityCaptureBuffer",
                return_value=quality_buffer,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "validate_context_against_configuration",
            ),
            patch(
                f"{RUNNER_MODULE}."
                "select_algorithm_configuration",
                return_value=algorithm_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_frame_processor",
                return_value=processor,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_frame_source",
                return_value=frame_source,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "run_realtime_trial",
                return_value=[],
            ),
            patch(
                f"{RUNNER_MODULE}."
                "write_quality_capture_artifacts_atomic",
                return_value=(
                        Path("quality_samples"),
                        Path(
                            "quality_samples_manifest.json"
                        ),
                ),
            ),
            patch(
                f"{RUNNER_MODULE}."
                "write_completed_run_artifacts_atomic",
                side_effect=OSError(
                    "artifact failure"
                ),
            ),
            patch(
                f"{RUNNER_MODULE}."
                "cleanup_quality_capture_artifacts",
            ) as cleanup_quality,
        ):
            with self.assertRaisesRegex(
                    OSError,
                    "artifact failure",
            ):
                execute_pure_python_run(
                    environment,
                    now_provider=lambda: next(
                        timestamps
                    ),
                )

        cleanup_quality.assert_called_once_with(
            self.context.output_directory
        )

    def test_required_camera_control_failure_does_not_write_artifacts(
            self,
    ) -> None:
        environment = {
            "VISIONLAB_INPUT_SOURCE": "camera",
            "VISIONLAB_CAMERA_INDEX": "0",
        }

        realtime_config = SimpleNamespace(
            target_fps=30.0,
            warmup_frames=30,
            measured_frames=500,
        )

        quality_config = QualityCaptureConfig(
            enabled=False,
            measured_frame_indices=(),
            image_format="png",
        )

        algorithm_config = {
            "name": "gamma_correction",
            "parameters": {
                "gamma_value": 0.6,
            },
        }

        with (
            patch(
                f"{RUNNER_MODULE}."
                "load_runner_context_from_environment",
                return_value=self.context,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_benchmark_config",
                return_value={},
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_realtime_config",
                return_value=realtime_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_controlled_illumination_realtime_config",
                return_value=realtime_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_experiment_config",
                return_value={},
            ),
            patch(
                f"{RUNNER_MODULE}."
                "load_quality_capture_config",
                return_value=quality_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "validate_context_against_configuration",
            ),
            patch(
                f"{RUNNER_MODULE}."
                "select_algorithm_configuration",
                return_value=algorithm_config,
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_frame_processor",
                return_value=object(),
            ),
            patch(
                f"{RUNNER_MODULE}."
                "create_frame_source",
                return_value=object(),
            ),
            patch(
                f"{RUNNER_MODULE}."
                "run_realtime_trial",
                side_effect=CameraControlError(
                    "Required camera control failed."
                ),
            ),
            patch(
                f"{RUNNER_MODULE}."
                "write_completed_run_artifacts_atomic",
            ) as write_artifacts,
            patch(
                f"{RUNNER_MODULE}."
                "write_quality_capture_artifacts_atomic",
            ) as write_quality_artifacts,
        ):
            with self.assertRaisesRegex(
                    CameraControlError,
                    "Required camera control failed",
            ):
                execute_pure_python_run(
                    environment,
                    now_provider=lambda: STARTED_AT,
                )

        write_artifacts.assert_not_called()
        write_quality_artifacts.assert_not_called()

    def test_camera_input_forwards_camera_controls(
            self,
    ) -> None:
        benchmark_config = {
            "test": "benchmark-config",
        }
        frame_source = object()

        camera_controls = (
            CameraControlRequest(
                name="auto_exposure",
                property_id=21,
                requested_value=0.25,
            ),
            CameraControlRequest(
                name="exposure",
                property_id=15,
                requested_value=-6.0,
            ),
        )

        with (
            patch(
                f"{RUNNER_MODULE}."
                "iter_camera_frames",
                return_value=frame_source,
            ) as iter_camera,
            patch(
                f"{RUNNER_MODULE}."
                "resolve_video_path",
            ) as resolve_video,
            patch(
                f"{RUNNER_MODULE}."
                "iter_video_frames",
            ) as iter_video,
        ):
            selected_source = (
                pure_python_runner
                .create_frame_source(
                    benchmark_config,
                    width=640,
                    height=480,
                    fps=30.0,
                    camera_controls=(
                        camera_controls
                    ),
                    environment={
                        "VISIONLAB_INPUT_SOURCE": (
                            "camera"
                        ),
                        "VISIONLAB_CAMERA_INDEX": "2",
                    },
                )
            )

        self.assertIs(
            selected_source,
            frame_source,
        )

        iter_camera.assert_called_once_with(
            2,
            width=640,
            height=480,
            fps=30.0,
            camera_controls=camera_controls,
            camera_controls_reporter=None,
        )

        resolve_video.assert_not_called()
        iter_video.assert_not_called()

    def test_missing_camera_control_profile_returns_empty_profile(
            self,
    ) -> None:
        profile = load_camera_control_profile(
            {}
        )

        self.assertIsNone(
            profile.auto_exposure
        )
        self.assertIsNone(
            profile.exposure
        )
        self.assertIsNone(
            profile.gain
        )
        self.assertIsNone(
            profile.auto_white_balance
        )
        self.assertIsNone(
            profile.white_balance_temperature
        )
        self.assertIsNone(
            profile.autofocus
        )
        self.assertIsNone(
            profile.focus
        )

    def test_camera_control_profile_is_loaded(
            self,
    ) -> None:
        profile = load_camera_control_profile(
            {
                "camera_control_profile": {
                    "auto_exposure": 0.25,
                    "exposure": -6.0,
                    "gain": 1.0,
                    "auto_white_balance": 0.0,
                    "white_balance_temperature": 4500.0,
                    "autofocus": 0.0,
                    "focus": 20.0,
                }
            }
        )

        self.assertEqual(
            profile.auto_exposure,
            0.25,
        )
        self.assertEqual(
            profile.exposure,
            -6.0,
        )
        self.assertEqual(
            profile.gain,
            1.0,
        )
        self.assertEqual(
            profile.auto_white_balance,
            0.0,
        )
        self.assertEqual(
            profile.white_balance_temperature,
            4500.0,
        )
        self.assertEqual(
            profile.autofocus,
            0.0,
        )
        self.assertEqual(
            profile.focus,
            20.0,
        )

    def test_camera_control_profile_must_be_object(
            self,
    ) -> None:
        with self.assertRaisesRegex(
                ControlledIlluminationPurePythonRunnerError,
                "camera_control_profile must be an object",
        ):
            load_camera_control_profile(
                {
                    "camera_control_profile": [
                        "exposure"
                    ]
                }
            )

    def test_unknown_camera_control_profile_field_is_rejected(
            self,
    ) -> None:
        with self.assertRaisesRegex(
                ControlledIlluminationPurePythonRunnerError,
                "Unsupported camera control profile fields",
        ):
            load_camera_control_profile(
                {
                    "camera_control_profile": {
                        "unknown_control": 1.0,
                    }
                }
            )

    def test_manual_camera_control_requires_explicit_auto_mode(
            self,
    ) -> None:
        with self.assertRaisesRegex(
                ControlledIlluminationPurePythonRunnerError,
                "explicit auto_exposure",
        ):
            load_camera_control_profile(
                {
                    "camera_control_profile": {
                        "exposure": -6.0,
                    }
                }
            )

    def test_camera_input_forwards_camera_controls_reporter(
            self,
    ) -> None:
        benchmark_config = {
            "test": "benchmark-config",
        }

        frame_source = object()

        camera_controls = (
            CameraControlRequest(
                name="exposure",
                property_id=15,
                requested_value=-6.0,
            ),
        )

        reporter = Mock()

        with patch(
                f"{RUNNER_MODULE}."
                "iter_camera_frames",
                return_value=frame_source,
        ) as iter_camera:
            selected_source = (
                pure_python_runner
                .create_frame_source(
                    benchmark_config,
                    width=640,
                    height=480,
                    fps=30.0,
                    camera_controls=(
                        camera_controls
                    ),
                    camera_controls_reporter=(
                        reporter
                    ),
                    environment={
                        "VISIONLAB_INPUT_SOURCE": (
                            "camera"
                        ),
                        "VISIONLAB_CAMERA_INDEX": "2",
                    },
                )
            )

        self.assertIs(
            selected_source,
            frame_source,
        )

        iter_camera.assert_called_once_with(
            2,
            width=640,
            height=480,
            fps=30.0,
            camera_controls=(
                camera_controls
            ),
            camera_controls_reporter=(
                reporter
            ),
        )

    def test_missing_picamera2_control_profile_returns_empty_profile(
            self,
    ) -> None:
        profile = load_picamera2_control_profile({})

        self.assertEqual(
            profile,
            Picamera2ControlProfile(),
        )

    def test_picamera2_control_profile_is_loaded(
            self,
    ) -> None:
        profile = load_picamera2_control_profile(
            {
                "picamera2_control_profile": {
                    "ae_enable": False,
                    "exposure_time_us": 10000,
                    "analogue_gain": 2.0,
                    "awb_enable": False,
                    "colour_gains": [
                        1.5,
                        1.8,
                    ],
                }
            }
        )

        self.assertEqual(
            profile,
            Picamera2ControlProfile(
                ae_enable=False,
                exposure_time_us=10000,
                analogue_gain=2.0,
                awb_enable=False,
                colour_gains=(
                    1.5,
                    1.8,
                ),
            ),
        )

    def test_unknown_picamera2_control_profile_field_is_rejected(
            self,
    ) -> None:
        with self.assertRaisesRegex(
                ControlledIlluminationPurePythonRunnerError,
                "Unsupported Picamera2 control profile fields",
        ):
            load_picamera2_control_profile(
                {
                    "picamera2_control_profile": {
                        "unsupported": 1,
                    }
                }
            )

    def test_invalid_picamera2_manual_exposure_is_rejected(
            self,
    ) -> None:
        with self.assertRaisesRegex(
                ControlledIlluminationPurePythonRunnerError,
                "ae_enable",
        ):
            load_picamera2_control_profile(
                {
                    "picamera2_control_profile": {
                        "exposure_time_us": 10000,
                    }
                }
            )

    def test_invalid_picamera2_colour_gains_are_rejected(
            self,
    ) -> None:
        with self.assertRaisesRegex(
                ControlledIlluminationPurePythonRunnerError,
                "colour_gains",
        ):
            load_picamera2_control_profile(
                {
                    "picamera2_control_profile": {
                        "awb_enable": False,
                        "colour_gains": [
                            1.5,
                        ],
                    }
                }
            )

    def test_picamera2_verification_tolerances_default_to_zero(
            self,
    ) -> None:
        tolerances = (
            load_picamera2_control_verification_tolerances(
                {}
            )
        )

        self.assertEqual(
            tolerances,
            Picamera2ControlVerificationTolerances(),
        )


    def test_picamera2_verification_tolerances_are_loaded(
            self,
    ) -> None:
        tolerances = (
            load_picamera2_control_verification_tolerances(
                {
                    "picamera2_control_verification": {
                        "exposure_time_abs_tolerance_us": 50.0,
                        "analogue_gain_abs_tolerance": 0.03,
                        "colour_gain_abs_tolerance": 0.001,
                    }
                }
            )
        )

        self.assertEqual(
            tolerances,
            Picamera2ControlVerificationTolerances(
                exposure_time_abs_tolerance_us=50.0,
                analogue_gain_abs_tolerance=0.03,
                colour_gain_abs_tolerance=0.001,
            ),
        )


    def test_invalid_picamera2_verification_tolerance_is_rejected(
            self,
    ) -> None:
        with self.assertRaisesRegex(
            ControlledIlluminationPurePythonRunnerError,
            "non-negative finite number",
        ):
            load_picamera2_control_verification_tolerances(
                {
                    "picamera2_control_verification": {
                        "analogue_gain_abs_tolerance": -0.1,
                    }
                }
            )

    def test_missing_jetson_control_profile_returns_empty_profile(
        self,
    ) -> None:
        profile = load_jetson_control_profile(
            {}
        )

        self.assertEqual(
            profile,
            JetsonControlProfile(),
        )

    def test_jetson_control_profile_is_loaded(
        self,
    ) -> None:
        profile = load_jetson_control_profile(
            {
                "jetson_control_profile": {
                    "ae_lock": True,
                    "exposure_time_ns": 5_000_000,
                    "gain": 2.5,
                    "awb_lock": False,
                    "wb_mode": 1,
                }
            }
        )

        self.assertEqual(
            profile,
            JetsonControlProfile(
                ae_lock=True,
                exposure_time_ns=5_000_000,
                gain=2.5,
                awb_lock=False,
                wb_mode=1,
            ),
        )

    def test_unknown_jetson_control_profile_field_is_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ControlledIlluminationPurePythonRunnerError,
            "Unsupported Jetson control profile fields",
        ):
            load_jetson_control_profile(
                {
                    "jetson_control_profile": {
                        "unsupported": 1,
                    }
                }
            )

    def test_invalid_jetson_control_profile_is_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ControlledIlluminationPurePythonRunnerError,
            "Invalid jetson_control_profile",
        ):
            load_jetson_control_profile(
                {
                    "jetson_control_profile": {
                        "gain": -1.0,
                    }
                }
            )


if __name__ == "__main__":
    unittest.main()
