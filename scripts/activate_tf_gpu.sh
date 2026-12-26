#!/usr/bin/env bash

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    echo "Activate .venv first:"
    echo "source .venv/bin/activate"
    return 1 2>/dev/null || exit 1
fi

SITE_PACKAGES="$VIRTUAL_ENV/lib/python3.12/site-packages"

CUDA_LIBS=(
    "$SITE_PACKAGES/nvidia/cuda_runtime/lib"
    "$SITE_PACKAGES/nvidia/cublas/lib"
    "$SITE_PACKAGES/nvidia/cudnn/lib"
    "$SITE_PACKAGES/nvidia/cufft/lib"
    "$SITE_PACKAGES/nvidia/curand/lib"
    "$SITE_PACKAGES/nvidia/cusolver/lib"
    "$SITE_PACKAGES/nvidia/cusparse/lib"
    "$SITE_PACKAGES/nvidia/nvjitlink/lib"
    "$SITE_PACKAGES/nvidia/cuda_nvrtc/lib"
    "$SITE_PACKAGES/nvidia/cuda_cupti/lib"
)

for lib in "${CUDA_LIBS[@]}"; do
    if [[ -d "$lib" ]]; then
        export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done

echo "TensorFlow GPU library paths configured."
