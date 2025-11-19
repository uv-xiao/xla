FROM us-docker.pkg.dev/ml-oss-artifacts-published/ml-public-container/ml-build:latest

# Set up environment variables for XLA build
ENV TF_NEED_CUDA=1
ENV TF_CUDA_COMPUTE_CAPABILITIES=8.0,9.0
ENV HERMETIC_PYTHON_VERSION=3.11

# Create a working directory
WORKDIR /xla

# The user will mount the XLA repo to /xla

# Install JAX for generating HLO/MLIR
RUN pip3 install -U "jax[cuda12]"
