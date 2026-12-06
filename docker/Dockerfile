# syntax=docker/dockerfile:1.7
#
# spolia image. Multi-arch (linux/amd64, linux/arm64) via conda-forge, which is
# the only channel shipping AutoDock Vina for aarch64 -- see
# docker/environment.yml for the measured reason.
#
#   docker buildx build -f docker/Dockerfile \
#     --platform linux/amd64,linux/arm64 -t spolia:dev .

# --- stage 1: the scientific environment -----------------------------------
FROM mambaorg/micromamba:1.5.8 AS env

USER root
COPY docker/environment.yml /tmp/environment.yml
# `create`, not `install`: install requires the prefix to exist already.
RUN micromamba create -y -p /opt/env -f /tmp/environment.yml \
    && micromamba clean -ay \
    && find /opt/env -name '*.a' -delete \
    && find /opt/env -name '__pycache__' -type d -prune -exec rm -rf {} + \
    && rm -rf /opt/env/share/man /opt/env/share/doc /opt/env/share/locale

# --- stage 2: build the wheel ----------------------------------------------
FROM python:3.12-slim AS wheel

WORKDIR /src
RUN pip install --no-cache-dir "hatchling>=1.25"
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m hatchling build -t wheel && ls -la dist

# --- stage 3: runtime -------------------------------------------------------
# debian-slim rather than the micromamba image: micromamba's entrypoint shell
# activation fights a clean ENTRYPOINT, and the solver is not needed at runtime.
FROM debian:bookworm-slim AS runtime

LABEL org.opencontainers.image.title="spolia" \
      org.opencontainers.image.description="Find sets of Enamine fragments that cover a binding pocket, with AutoDock Vina and Optuna." \
      org.opencontainers.image.source="https://github.com/ytworks/spolia" \
      org.opencontainers.image.licenses="Apache-2.0"

COPY --from=env /opt/env /opt/env
ENV PATH="/opt/env/bin:${PATH}"

COPY --from=wheel /src/dist/*.whl /tmp/
# --no-deps is the single most important line here: every scientific
# dependency already comes from conda-forge, and letting pip resolve would
# reinstall RDKit from PyPI on top of a working conda install.
RUN /opt/env/bin/pip install --no-cache-dir --no-deps /tmp/*.whl \
    && rm -f /tmp/*.whl \
    && find /opt/env -name '__pycache__' -type d -prune -exec rm -rf {} +

# Non-root, and friendly to `docker run --user $(id -u):$(id -g)`: group-writable
# /work so a host-owned bind mount is usable whatever uid the caller has.
RUN useradd --uid 1000 --gid 0 --create-home --home-dir /home/spolia spolia \
    && mkdir -p /work \
    && chmod 0775 /work \
    && chgrp 0 /work

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh

ENV SPOLIA_WORKDIR=/work \
    SPOLIA_OUTPUT=json \
    SPOLIA_VINA_BIN=/opt/env/bin/vina \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /work
USER 1000:0

# `spolia doctor --json` is the canonical "is my setup right" call, and it is
# also the health check: it verifies vina, the chemistry stack, the cgroup-aware
# core count, free disk and that SQLite WAL works on this filesystem.
HEALTHCHECK --interval=1m --timeout=30s --start-period=5s --retries=2 \
    CMD ["/opt/env/bin/spolia", "doctor", "--json"]

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["--help"]
