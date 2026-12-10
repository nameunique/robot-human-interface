"""Exercise the complete Volodka video pipeline on a recorded squat."""

from __future__ import annotations

from math import radians
from statistics import median

import pytest

from robot_human_interface.camera import OpenCVVideoSource
from robot_human_interface.control import (
    StandingBalanceController,
    SupportIntent,
    SupportPhase,
    SupportStateMachine,
    load_standing_balance_config,
    load_support_control_config,
)
from robot_human_interface.model_profiles import get_model_profile
from robot_human_interface.pipeline import DefaultTeleopPipeline
from robot_human_interface.resources import ResourceLocator
from robot_human_interface.session import SessionConfig, SourceKind, SourceSpec
from robot_human_interface.simulation import HumanoidSimulation, HumanoidState
from robot_human_interface.skeleton import RobotJointCommand


def test_volodka_follows_full_squat_video(monkeypatch: pytest.MonkeyPatch) -> None:
    import robot_human_interface.camera as camera

    def unpaced_video_source(*args, **kwargs) -> OpenCVVideoSource:
        # Keep the original media timestamps while bypassing wall-clock pacing.
        kwargs["realtime"] = False
        return OpenCVVideoSource(*args, **kwargs)

    monkeypatch.setattr(camera, "OpenCVVideoSource", unpaced_video_source)
    clip = ResourceLocator().asset("videos", "external", "dvids_stationary_squat.mp4")
    source = SourceSpec(SourceKind.STOCK_VIDEO, "squat-regression", "Приседание", path=clip)
    pipeline = DefaultTeleopPipeline(SessionConfig(source, model_profile="volodka"))

    try:
        pipeline.start()
        simulation = pipeline.simulation
        assert simulation.model.neq == 0, "this acceptance test requires a free base"
        step_simulation = simulation.step

        def verify_contact_at_each_tick(steps: int = 1) -> HumanoidState:
            state = step_simulation(steps)
            assert state.non_foot_ground_contact_count == 0, (
                f"non-sole floor contact at {state.simulation_time_s:.3f}s"
            )
            return state

        monkeypatch.setattr(simulation, "step", verify_contact_at_each_tick)

        heights = []
        loaded_frames = 0
        evaluated_frames = 0
        commands = 0
        for frame_number in range(817):
            snapshot = pipeline.step()
            assert snapshot is not None, f"unexpected EOF at frame {frame_number}"
            assert snapshot.playback is not None
            assert snapshot.playback.frame_index == frame_number
            telemetry = snapshot.telemetry
            assert telemetry["model_profile"] == "volodka"
            assert telemetry["hardware_mapping_verified"] is False
            if snapshot.safe_command is not None:
                assert snapshot.safe_command.hardware_mapping_verified is False
                commands += 1

            position_s = snapshot.playback.position_s
            height_m = telemetry["base_height_m"]
            both_feet_loaded = (
                telemetry["left_foot_in_contact"] and telemetry["right_foot_in_contact"]
            )
            heights.append((position_s, height_m, both_feet_loaded))
            if position_s >= 2.0:
                assert telemetry["base_tilt_rad"] < radians(10), (
                    f"excessive tilt at {position_s:.3f}s"
                )
                evaluated_frames += 1
                loaded_frames += int(both_feet_loaded)

        assert pipeline.step() is None, "expected EOF after all 817 frames"
        assert commands > 800, "expected actuator targets throughout the squat clip"
        assert loaded_frames / evaluated_frames > 0.98

        standing_height = median(height for time_s, height, _ in heights if 3.0 <= time_s < 9.0)
        _, low_height, both_feet_at_lowest = min(
            (entry for entry in heights if 10.0 <= entry[0] <= 22.0),
            key=lambda entry: entry[1],
        )
        descent_m = standing_height - low_height
        assert descent_m >= 0.030, f"squat lowered the base only {descent_m * 1000:.1f} mm"
        assert both_feet_at_lowest, "both soles must support the robot at the deepest point"
        assert heights[-1][1] == pytest.approx(standing_height, abs=0.005), (
            "robot did not rise to its starting height by the end of the clip"
        )
    finally:
        pipeline.close()


@pytest.mark.parametrize("intent", (SupportIntent.RIGHT_SWING, SupportIntent.LEFT_SWING))
def test_volodka_can_lift_either_leg_after_squat(intent: SupportIntent) -> None:
    profile = get_model_profile("volodka")
    with HumanoidSimulation(
        profile.scene_path("free"), joint_config_path=profile.joints_path(),
    ) as sim:
        balance_path = profile.balance_path()
        standing = StandingBalanceController.from_simulation(
            sim, load_standing_balance_config(balance_path),
        )
        support = SupportStateMachine.from_simulation(sim, load_support_control_config(balance_path))
        dt_s = float(sim.model.opt.timestep)
        initial_reference = RobotJointCommand.humanoid(0.0, sim.home_positions_rad, 1.0)
        state = sim.get_state()

        def step(squat_requested: bool, requested_intent: SupportIntent) -> None:
            nonlocal state
            reference = standing.update(
                initial_reference, state, dt_s=dt_s,
                squat_active=squat_requested, squat_observation_fresh=True,
                squat_depth_ratio=float(squat_requested),
                allow_squat=support.phase is SupportPhase.DOUBLE_SUPPORT,
            )
            diagnostics = standing.last_diagnostics
            assert diagnostics is not None
            if squat_requested or not diagnostics.squat_ready_for_support:
                requested_intent = SupportIntent.DOUBLE_SUPPORT
            command = support.update(reference, state, dt_s=dt_s, intent=requested_intent)
            sim.apply_joint_command(command)
            state = sim.step()
            assert state.non_foot_ground_contact_count == 0

        for _ in range(round(2.0 / dt_s)):
            step(False, SupportIntent.DOUBLE_SUPPORT)
        standing_height = state.base_position_m[2]

        for _ in range(round(4.0 / dt_s)):
            step(True, intent)
            assert support.phase is SupportPhase.DOUBLE_SUPPORT
        assert standing_height - state.base_position_m[2] >= 0.030
        diagnostics = standing.last_diagnostics
        assert diagnostics is not None and not diagnostics.squat_ready_for_support

        for _ in range(round(12.0 / dt_s)):
            step(False, intent)
            if support.phase is SupportPhase.HOLD_SWING:
                break
        diagnostics = standing.last_diagnostics
        assert diagnostics is not None and diagnostics.squat_ready_for_support
        assert support.phase is SupportPhase.HOLD_SWING
        for _ in range(round(1.0 / dt_s)):
            step(False, intent)
            assert support.phase is SupportPhase.HOLD_SWING

        if intent is SupportIntent.RIGHT_SWING:
            swing_height, stance_height = state.right_foot_position_m[2], state.left_foot_position_m[2]
            swing_force, stance_force = state.right_foot_normal_force_n, state.left_foot_normal_force_n
        else:
            swing_height, stance_height = state.left_foot_position_m[2], state.right_foot_position_m[2]
            swing_force, stance_force = state.left_foot_normal_force_n, state.right_foot_normal_force_n
        assert swing_height - stance_height > 0.005
        assert swing_force < 1.0 and stance_force > 20.0

        for _ in range(round(10.0 / dt_s)):
            step(False, SupportIntent.DOUBLE_SUPPORT)
            if support.phase is SupportPhase.DOUBLE_SUPPORT:
                break
        assert support.phase is SupportPhase.DOUBLE_SUPPORT
        for _ in range(round(0.6 / dt_s)):
            step(False, SupportIntent.DOUBLE_SUPPORT)
        assert state.left_foot_normal_force_n > 5.0
        assert state.right_foot_normal_force_n > 5.0
