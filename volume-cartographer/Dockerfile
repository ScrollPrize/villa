# syntax=docker/dockerfile:1.7

FROM ubuntu:26.04 AS builder
ARG DEBIAN_FRONTEND=noninteractive

# The minimal Ubuntu image has no CA store. BuildKit verifies the HTTPS download
# and its pinned digest; the signed ca-certificates package replaces this seed
# during dependency installation. Never bootstrap APT using plaintext HTTP.
ADD --checksum=sha256:50a6277ec69113f00c5fd45f09e8b97a4b3e32daa35d3a95ab30137a55386cef \
    https://curl.se/ca/cacert-2025-02-25.pem /tmp/vc-bootstrap-ca.pem
RUN install -D -m 0644 /tmp/vc-bootstrap-ca.pem /etc/ssl/certs/ca-certificates.crt \
 && rm /tmp/vc-bootstrap-ca.pem

# Link the published ghcr image to the repo so repo admins manage it
# (vs. needing org-owner access to package settings).
LABEL org.opencontainers.image.source="https://github.com/ScrollPrize/villa"
LABEL org.opencontainers.image.description="volume-cartographer CI builder (Ubuntu 26.04 resolute)"
LABEL org.opencontainers.image.licenses="GPL-3.0"

# Build deps live in scripts/install_build_deps.sh — the single source of
# truth shared with local builds. The BuildKit cache mount stays
# here so apt layer caching still applies.
COPY volume-cartographer/scripts/install_build_deps.sh /tmp/install_build_deps.sh
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    bash /tmp/install_build_deps.sh ci-tooling \
 && rm -f /tmp/install_build_deps.sh

FROM builder AS build
# Built from the repository root (Dockerfile.dockerignore limits it): CMake finds the
# sibling projects at ../vc_reader and ../vc_object_store.
COPY volume-cartographer /src
COPY vc_reader /vc_reader
COPY vc_object_store /vc_object_store
WORKDIR /src
RUN cmake --preset ci-release-gcc \
 && cmake --build --preset ci-release-gcc \
 # Lay the tree out as /usr/local/{bin,lib}. The apps resolve their internal
 # shared libs via the install RPATH ($ORIGIN/../lib, set in CMakeLists.txt).
 && cmake --install build/ci-release-gcc --prefix /usr/local --component vc_runtime

FROM build AS runtime

RUN install -m 0755 /dev/stdin /usr/local/bin/vc3d <<'BASH'
#!/usr/bin/env bash
set -euo pipefail
exec env OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE OMP_NESTED=FALSE nice ionice VC3D "$@"
BASH
