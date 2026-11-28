# The RoboVerse evaluation container: MuJoCo on CPU, headless rendering, one command in, result files out.
#
#   docker build -t roboverse-eval -f docker/eval/Dockerfile .
#   docker run --rm -v "$PWD/roboverse_data:/opt/roboverse/roboverse_data" -v "$PWD/out:/out" roboverse-eval \
#       bench run --task pick_cube --sim mujoco --policy replay --episodes 10 --out /out/pick_cube.json
#
# Assets and demos download from the Hub into the mounted roboverse_data on first use (asset paths are relative
# to /opt/roboverse, the working directory). A served policy is reached with --policy-url (use --network host or
# the compose network); nothing in the image phones home. Built and smoke-tested by .github/workflows/eval-image.yml.
FROM python:3.11-slim-bookworm

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# EGL / OSMesa for MuJoCo's offscreen renderer (metasim picks MUJOCO_GL at the entry point), libglib for OpenCV.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libegl1 libgl1 libgl1-mesa-dri libglib2.0-0 libosmesa6 libxext6 libxrender1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/roboverse

# CPU torch first so the resolver never pulls the CUDA build; both packages from this checkout, MetaSim first.
COPY packages/metasim /opt/roboverse/packages/metasim
RUN python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install "./packages/metasim[mujoco]"

COPY pyproject.toml LICENSE NOTICE THIRD_PARTY_NOTICES.md README.md metasim.toml /opt/roboverse/
COPY roboverse_pack /opt/roboverse/roboverse_pack
COPY roboverse_learn /opt/roboverse/roboverse_learn
RUN python -m pip install ".[mujoco]" \
    && python -m metasim doctor --backend mujoco

VOLUME ["/opt/roboverse/roboverse_data"]
ENTRYPOINT ["python", "-m", "metasim"]
CMD ["bench", "list"]
