# The RoboVerse evaluation container: MuJoCo on CPU, headless rendering, one command in, result files out.
#
#   docker build -t roboverse-eval -f docker/eval/Dockerfile .
#   docker run --rm -v "$PWD/roboverse_data:/opt/roboverse/roboverse_data" -v "$PWD/out:/out" roboverse-eval \
#       bench run --task pick_cube --sim mujoco --policy replay --episodes 10 --out /out/pick_cube.json
#
# Reproducible by construction: the base image is pinned by digest, every third-party package comes from
# requirements/bench-cpu.lock.txt (tools/release/lock.sh; the engine versions are the `tested` ones of
# metasim/sim/_versions.py), and the two RoboVerse packages are installed from this checkout with --no-deps.
# /opt/roboverse/IMAGE_FREEZE.txt lists what was installed; the OCI labels carry the release version, the git
# commit, the result schema version and the wire protocol, so a result file maps back to the image bytes.
#
# Assets and demos download from the Hub into the mounted roboverse_data on first use (asset paths are relative
# to /opt/roboverse, the working directory). A served policy is reached with --policy-url (use --network host or
# the compose network); nothing in the image phones home. Built and smoke-tested by .github/workflows/eval-image.yml.
FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ARG VERSION=dev
ARG GIT_SHA=unknown
LABEL org.opencontainers.image.title="roboverse-eval" \
      org.opencontainers.image.description="RoboVerse benchmark evaluation (MuJoCo on CPU): python -m metasim" \
      org.opencontainers.image.source="https://github.com/RoboVerseOrg/RoboVerse" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      ai.roboverse.bench.schema="roboverse.bench.result/1" \
      ai.roboverse.bench.protocol="roboverse.bench.remote/1"

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# EGL / OSMesa for MuJoCo's offscreen renderer (metasim picks MUJOCO_GL at the entry point), libglib for OpenCV.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libegl1 libgl1 libgl1-mesa-dri libglib2.0-0 libosmesa6 libxext6 libxrender1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/roboverse

# Every dependency at its locked version; the lock carries the CPU torch index, so no CUDA wheel can be pulled.
COPY requirements/bench-cpu.lock.txt /opt/roboverse/requirements/bench-cpu.lock.txt
RUN python -m pip install --no-deps -r requirements/bench-cpu.lock.txt

# The two packages from this checkout, MetaSim first, without re-resolving anything.
COPY packages/metasim /opt/roboverse/packages/metasim
COPY pyproject.toml LICENSE NOTICE THIRD_PARTY_NOTICES.md README.md metasim.toml /opt/roboverse/
COPY roboverse_pack /opt/roboverse/roboverse_pack
COPY roboverse_learn /opt/roboverse/roboverse_learn
RUN python -m pip install --no-deps "./packages/metasim" \
    && python -m pip install --no-deps "." \
    && python -m pip check \
    && python -m pip freeze > /opt/roboverse/IMAGE_FREEZE.txt \
    && python -m metasim doctor --backend mujoco

VOLUME ["/opt/roboverse/roboverse_data"]
ENTRYPOINT ["python", "-m", "metasim"]
CMD ["bench", "list"]
