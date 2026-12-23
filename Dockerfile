FROM fedora:45
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
WORKDIR /app

COPY uv.toml workstation.toml ./
RUN uv venv --python 3.13
# Newer numpy and scipy releases have no variants on the index.
RUN uv pip install --no-cache --preview-features wheel-variants \
        --variants-target workstation.toml --only-binary :all: \
        numpy==2.5.4 scipy==1.18.1 array-api-compat==1.16.0 jax

COPY src ./src
ENV SCIPY_ARRAY_API=1
ENTRYPOINT [".venv/bin/python", "src/lithography.py"]
