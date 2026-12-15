# syntax=docker/dockerfile:1
# Inherit Nomad, uv and the filesystem layout from the repository Dockerfile.
ARG NOMAD_BASE=nomad:base
FROM ${NOMAD_BASE}

RUN apt-get update \
    && apt-get install -y --no-install-recommends openbabel python3-openbabel \
    && rm -rf /var/lib/apt/lists/*

# The host serves PubChem and DiffUnet2. The same wheel is available to uv
# when nomad build env creates the isolated MIST environment.
COPY container/demo/pyproject.toml /opt/nomad/demo/
COPY container/demo/src/ /opt/nomad/demo/src/
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=secret,id=nomad_build_ca,target=/etc/ssl/certs/ca-certificates.crt \
    uv build --no-sources --wheel /opt/nomad/demo --out-dir /opt/nomad/dist \
    && uv pip install --python /opt/nomad/.venv/bin/python /opt/nomad/dist/nomad_demo_server-*.whl
