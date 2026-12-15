# syntax=docker/dockerfile:1
FROM python:3.14-slim AS base
# Pin the uv cache format used by independently built environments.
COPY --from=ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 /uv /uvx /bin/

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_CERTS=1 \
    UV_CACHE_DIR=/var/cache/packages \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=symlink \
    UV_PREVIEW_FEATURES=content-addressed-cache \
    UV_VENV_RELOCATABLE=1 \
    NOMAD_CACHE=/var/cache/nomad \
    HF_HOME=/var/cache/nomad/huggingface \
    HF_HUB_DISABLE_UPDATE_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        git-lfs \
    && mkdir -p /run/secrets \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p "$NOMAD_CACHE" "$MPLCONFIGDIR" "$HF_HOME" \
    && mkdir -p /opt/nomad /etc/nomad /var/cache/nomad \
    && chmod -R 755 /opt/nomad /etc/nomad "$NOMAD_CACHE" "$MPLCONFIGDIR" "$HF_HOME"

# Add runtime secret defaults
ADD ./container/git-credentials-k8-secrets.sh /usr/local/bin/git-credential-k8s-secret
RUN chmod 755 /usr/local/bin/git-credential-k8s-secret \
    && git config --system credential.helper /usr/local/bin/git-credential-k8s-secret

FROM base AS builder
COPY pyproject.toml uv.lock README.md /opt/nomad/
COPY src/oci/pyproject.toml /opt/nomad/src/oci/
RUN --mount=type=secret,id=nomad_build_ca,target=/etc/ssl/certs/ca-certificates.crt \
    uv sync --frozen --no-dev --no-install-project --directory /opt/nomad

# Supply the same Nomad wheel to uv when creating model environments, including
# for builds of a version that has not been published to a package index yet.
COPY src/nomad/ /opt/nomad/src/nomad/
RUN --mount=type=secret,id=nomad_build_ca,target=/etc/ssl/certs/ca-certificates.crt \
    uv build --no-sources --wheel /opt/nomad --out-dir /opt/nomad/dist \
    && uv pip install --no-deps --python /opt/nomad/.venv/bin/python /opt/nomad/dist/*.whl

# Keep the linked packages and uv's wheel lookup data so later installs can
# reuse the same wheels as uv.lock, including the CUDA build of Torch on PyPI.
FROM base
COPY --from=builder ${UV_CACHE_DIR}/archive-v0/ ${UV_CACHE_DIR}/archive-v0/
COPY --from=builder ${UV_CACHE_DIR}/wheels-v8/ ${UV_CACHE_DIR}/wheels-v8/
COPY --from=builder /opt/nomad/.venv/ /opt/nomad/.venv/
COPY --from=builder /opt/nomad/dist/ /opt/nomad/dist/
RUN ln -sf /opt/nomad/.venv/bin/nomad /usr/local/bin/
ENV UV_FIND_LINKS=/opt/nomad/dist
