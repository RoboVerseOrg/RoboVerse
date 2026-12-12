"""EmbodiedGen demo assets shared by the mug and pouring tasks."""

from metasim.utils.hf_util import register_upstream_mirror

EMBODIEDGEN_REVISION = "58258b50a0fc95034f2f3cc03b332ec6f72b91fd"


def register_demo_assets() -> None:
    """Fetch missing demo files from their publisher until the data repo mirrors them."""
    register_upstream_mirror(
        "assets/EmbodiedGenData/demo_assets",
        f"https://huggingface.co/datasets/HorizonRobotics/EmbodiedGenData/resolve/{EMBODIEDGEN_REVISION}/demo_assets",
    )
