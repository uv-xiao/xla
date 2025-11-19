# Chapter 0: Environment Setup

To ensure a consistent environment for building XLA and generating CUDA code, we will use a Docker container. This setup includes the necessary compilers (Bazel, Clang) and libraries (JAX).

## 1. Build the Docker Image

We have provided a `Dockerfile` that extends the standard ML build image and installs JAX.

**Dockerfile**:
```dockerfile
FROM us-docker.pkg.dev/ml-oss-artifacts-published/ml-public-container/ml-build:latest

# Set up environment variables for XLA build
ENV TF_NEED_CUDA=1
ENV TF_CUDA_COMPUTE_CAPABILITIES=8.0,9.0
ENV HERMETIC_PYTHON_VERSION=3.11

# Create a working directory
WORKDIR /xla

# Install JAX for generating HLO/MLIR
RUN pip3 install -U "jax[cuda12]"
```

Build the image:
```bash
docker build -t xla-cuda-build .
```

## 2. Run the Container

Start the container, mounting your local XLA repository to `/xla`.

```bash
docker run -itd --rm \
  --name xla_build \
  -v $(pwd):/xla \
  xla-cuda-build bash
```

## 3. Configure XLA

Inside the container, configure the build for CUDA.

```bash
docker exec xla_build ./configure.py --backend=CUDA --cuda_compute_capabilities=8.0
```

## 4. Verify Setup

Verify that JAX is installed and can run (it may warn about missing GPUs if you don't have one passed through, which is fine for our purposes).

```bash
docker exec xla_build python3 -c "import jax; print(jax.devices())"
```

Now you are ready to proceed with the tutorial!
