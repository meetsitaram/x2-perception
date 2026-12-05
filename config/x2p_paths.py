"""Python side of config/x2p_paths.sh: where the X2 robot description is. Same order: PA_ROBOT_DIR / X2P_ROBOT_DESC if
set, else this repo's third_party/x2_robot_description (setup/fetch_x2_description.sh), else the gwbc-x2 copy used until
2026-12-05. Scripts that cannot import this file carry the same three lines inline."""
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
GWBC_ROBOT_DESC = pathlib.Path.home() / "Projects/gwbc-x2/gear_sonic/data/assets/robot_description"


def robot_desc() -> str:
    env = os.environ.get("PA_ROBOT_DIR") or os.environ.get("X2P_ROBOT_DESC")
    if env:
        return env
    own = ROOT / "third_party/x2_robot_description"
    return str(own if (own / "mjcf/x2_ultra.xml").exists() else GWBC_ROBOT_DESC)
