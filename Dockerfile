# syntax=docker/dockerfile:1
FROM python:3.14-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_CERTS=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_TORCH_BACKEND=cu130 \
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

# Install the dependencies
COPY pyproject.toml uv.lock README.md /opt/nomad/
COPY src/oci/pyproject.toml /opt/nomad/src/oci/
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=secret,id=nomad_build_ca,target=/etc/ssl/certs/ca-certificates.crt \
    uv sync --frozen --no-install-project --directory /opt/nomad

# Supply the same Nomad wheel to uv when creating model environments, including
# for builds of a version that has not been published to a package index yet.
COPY src/nomad/ /opt/nomad/src/nomad/
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=secret,id=nomad_build_ca,target=/etc/ssl/certs/ca-certificates.crt \
    uv sync --frozen --no-editable --directory /opt/nomad \
    && uv build --no-sources --wheel /opt/nomad --out-dir /opt/nomad/dist \
    && ln -sf /opt/nomad/.venv/bin/nomad /usr/local/bin/
ENV UV_FIND_LINKS=/opt/nomad/dist
