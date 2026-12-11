"""The Gazebo homing target has matching geometry and stands on the ground."""

import importlib.util
import math
import os
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

import pytest


ROOT = Path(__file__).resolve().parents[1]
TARGET_SDF = ROOT / "gazeboModels" / "homing" / "target_cylinder.sdf"


def _target_renderer():
    renderer_path = ROOT / "Dockerfiles" / "render_homing_target.py"
    assert renderer_path.is_file(), "homing target SDF renderer is missing"
    spec = importlib.util.spec_from_file_location("render_homing_target", renderer_path)
    assert spec is not None and spec.loader is not None
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    return renderer


def _fake_container_tools(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    docker_log = tmp_path / "docker-calls"
    docker = fake_bin / "docker"
    docker.write_text(
        f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{docker_log}'\n"
        'if [ "$1" = "ps" ]; then exit 0; fi\n'
    )
    docker.chmod(0o755)
    xhost = fake_bin / "xhost"
    xhost.write_text("#!/bin/sh\nexit 0\n")
    xhost.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
    return env, docker_log


def test_homing_target_geometry_and_spawn_height():
    model = ET.parse(TARGET_SDF)
    for kind in ("visual", "collision"):
        cylinder = model.find(f"./model/link/{kind}/geometry/cylinder")
        assert cylinder is not None
        assert float(cylinder.findtext("radius")) == 0.75
        assert float(cylinder.findtext("length")) == 3.0

    launch = (ROOT / "Dockerfiles" / "sitl_hummingbird_run.sh").read_text()
    spawn = re.search(r"spawn_sdf[^\n]*--model-name=homing_target[^\n]*-z\s+([\d.]+)", launch)
    assert spawn is not None
    assert float(spawn.group(1)) == 1.5


def test_homing_target_sdf_uses_constant_xy_velocity_plugin():
    model = ET.parse(TARGET_SDF)
    root = model.getroot().find("./model")
    assert root is not None
    assert root.findtext("static") == "0"
    assert root.findtext("./link/kinematic") == "true"
    assert root.findtext("./link/gravity") == "false"

    plugin = root.find("./plugin[@filename='libhoming_target_velocity.so']")
    assert plugin is not None
    assert float(plugin.findtext("velocity_x_m_s")) == 0.0
    assert float(plugin.findtext("velocity_y_m_s")) == 0.0


def test_target_sdf_renderer_defaults_to_stationary_target(tmp_path):
    destination = tmp_path / "target.sdf"
    _target_renderer().render_target_sdf(TARGET_SDF, destination)

    plugin = ET.parse(destination).getroot().find("./model/plugin")
    assert plugin is not None
    assert float(plugin.findtext("velocity_x_m_s")) == 0.0
    assert float(plugin.findtext("velocity_y_m_s")) == 0.0


def test_target_sdf_renderer_preserves_signed_large_velocities(tmp_path):
    destination = tmp_path / "target.sdf"
    _target_renderer().render_target_sdf(TARGET_SDF, destination, -1.25, 1e100)

    plugin = ET.parse(destination).getroot().find("./model/plugin")
    assert plugin is not None
    assert float(plugin.findtext("velocity_x_m_s")) == -1.25
    assert float(plugin.findtext("velocity_y_m_s")) == 1e100


@pytest.mark.parametrize("value", ["not-a-number", math.nan, math.inf, -math.inf])
def test_target_sdf_renderer_rejects_non_finite_velocities(tmp_path, value):
    with pytest.raises(ValueError, match="finite"):
        _target_renderer().render_target_sdf(TARGET_SDF, tmp_path / "target.sdf", value, 0.0)


def test_sitl_launcher_help_lists_target_velocity_flags(tmp_path):
    env, docker_log = _fake_container_tools(tmp_path)
    # The wrapper should forward help without touching Docker.
    result = subprocess.run(
        ["bash", str(ROOT / "run_camera_homing_sitl.sh"), "--help"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--target-vx" in result.stdout
    assert "--target-vy" in result.stdout
    assert not docker_log.exists()


@pytest.mark.parametrize("value", ["not-a-number", "nan", "inf"])
def test_sitl_launcher_rejects_invalid_velocity_before_docker_calls(tmp_path, value):
    env, docker_log = _fake_container_tools(tmp_path)
    result = subprocess.run(
        ["bash", str(ROOT / "run_camera_homing_sitl.sh"), "--target-vx", value],
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "finite" in result.stderr
    assert not docker_log.exists()


def test_sitl_launcher_passes_target_velocity_into_container(tmp_path):
    env, docker_log = _fake_container_tools(tmp_path)

    subprocess.run(
        [
            "bash",
            str(ROOT / "run_camera_homing_sitl.sh"),
            "--target-vx",
            "1.25",
            "--target-vy",
            "-0.5",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    docker_calls = docker_log.read_text()
    assert "--env=HOMING_TARGET_VX=1.25" in docker_calls
    assert "--env=HOMING_TARGET_VY=-0.5" in docker_calls


def test_default_homing_launch_does_not_require_host_python(tmp_path):
    env, docker_log = _fake_container_tools(tmp_path)
    fake_bin = Path(env["PATH"].split(os.pathsep)[0])
    python = fake_bin / "python3"
    python.write_text("#!/bin/sh\nexit 127\n")
    python.chmod(0o755)

    result = subprocess.run(
        ["bash", str(ROOT / "run_camera_homing_sitl.sh")],
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert any(line.startswith("run ") for line in docker_log.read_text().splitlines())
