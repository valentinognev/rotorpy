import argparse
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def render_target_sdf(
    source_path: Path,
    destination_path: Path,
    velocity_x_m_s: float = 0.0,
    velocity_y_m_s: float = 0.0,
) -> None:
    try:
        velocity_x_m_s = float(velocity_x_m_s)
        velocity_y_m_s = float(velocity_y_m_s)
    except (TypeError, ValueError) as error:
        raise ValueError("target velocity components must be finite numbers") from error

    if not math.isfinite(velocity_x_m_s) or not math.isfinite(velocity_y_m_s):
        raise ValueError("target velocity components must be finite")

    tree = ET.parse(source_path)
    plugin = tree.getroot().find("./model/plugin[@name='homing_target_velocity']")
    if plugin is None:
        raise ValueError("target SDF is missing the homing target velocity plugin")

    for name, value in (
        ("velocity_x_m_s", velocity_x_m_s),
        ("velocity_y_m_s", velocity_y_m_s),
    ):
        element = plugin.find(name)
        if element is None:
            raise ValueError(f"target SDF is missing plugin parameter {name}")
        element.text = repr(value)

    tree.write(destination_path, encoding="utf-8", xml_declaration=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--target-vx", default="0")
    parser.add_argument("--target-vy", default="0")
    args = parser.parse_args()

    try:
        render_target_sdf(args.source, args.destination, args.target_vx, args.target_vy)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
