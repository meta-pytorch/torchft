FROM ghcr.io/pyo3/maturin:v1.16.0@sha256:50bf2ff99eeff7b09332bad9baf4a5e925e2502304ae2f88f48ce8c06fd9957c

# protoc release assets are named linux-x86_64 / linux-aarch_64.
RUN case "$(uname -m)" in \
      x86_64) PROTOC_ARCH=x86_64 ;; \
      aarch64) PROTOC_ARCH=aarch_64 ;; \
      *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;; \
    esac && \
    PB_REL="https://github.com/protocolbuffers/protobuf/releases" && \
    curl -fL -o protoc.zip $PB_REL/download/v25.1/protoc-25.1-linux-${PROTOC_ARCH}.zip && \
    unzip protoc.zip -d /usr/ && \
    rm protoc.zip

#ENTRYPOINT ["/bin/bash"]