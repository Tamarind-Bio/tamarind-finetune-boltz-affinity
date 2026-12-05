# syntax=docker/dockerfile:1
# Boltz-2 affinity-head finetuning + serving. Everything the run needs is baked here: the runtime has no network.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04
# devel (not runtime): cuequivariance and trifast JIT-compile CUDA kernels at run time and need nvcc + g++.

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget curl ca-certificates build-essential \
    python3 python3-pip python3-dev python-is-python3 \
    && rm -rf /var/lib/apt/lists/*
# run.sh calls `python`; Ubuntu's python3 package ships only `python3`, and python-is-python3 is the package that adds
# /usr/bin/python (staging 2026-12-03: `run.sh: line 7: python: command not found`, exit 127). Checked at build time.
RUN python --version

RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel

# Every pip install passes -c: boltz's own metadata is open-ended (torch>=2.2, cuequivariance_ops_cu12>=0.5.0), so a
# later rebuild would otherwise resolve a different torch against the same cuequivariance pin. constraints.txt is the
# freeze of the image the built-in tool was validated on (a conflict is a loud resolver error, not an ABI break), except click:
# the freeze names 8.4.2, but boltz 2.2.1 pins click==8.1.7 and pip refuses the install (ResolutionImpossible, staging build
# 2026-12-03). 8.1.7 also resolves together with the SDK.
# Kept outside /app, and not exported as PIP_CONSTRAINT, so it cannot constrain anything pip installs at run time.
COPY constraints.txt /opt/boltz-build/constraints.txt

# The Boltz-2 affinity fork (molecularinformatics/Boltz2_affinity, MIT) = jwohlwend/boltz + the affinity-head
# finetuning scripts (scripts/train, scripts/process), at the commit the built-in tool is validated on.
# `boltz` console script = boltz.main:cli.
ENV BOLTZ_AFFINITY_COMMIT=bc06a0bf2446b6d6ec2953bcb1606a363a31d41d
RUN git clone https://github.com/molecularinformatics/Boltz2_affinity.git /opt/boltz-affinity \
    && cd /opt/boltz-affinity && git checkout ${BOLTZ_AFFINITY_COMMIT}
RUN python3 -m pip install --no-cache-dir -c /opt/boltz-build/constraints.txt -e "/opt/boltz-affinity[cuda]"

# trifast: triangle-attention kernels the affinity config requests (use_trifast: true). Best effort: falls back to the
# pure-torch path if no wheel exists for the architecture.
RUN python3 -m pip install --no-cache-dir -c /opt/boltz-build/constraints.txt trifast \
    || echo "trifast unavailable; using the torch fallback"

# The Tamarind SDK from the pinned commit of the public repo (PyPI 0.7.1 lacks tm.log_dataset), plus openpyxl for
# .xlsx training tables.
RUN python3 -m pip install --no-cache-dir -c /opt/boltz-build/constraints.txt \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz \
    openpyxl tqdm

# Boltz-2 weights and the CCD molecule library, from the public boltz-community/boltz-2 Hugging Face repo at a pinned
# revision, checked against the sha256 of the LFS objects. Outside /app. mols.tar stays beside the extracted mols/:
# `boltz predict` calls download_boltz2(), which re-downloads the tar when it is missing, and the run has no network.
ENV BOLTZ_CACHE=/opt/boltz-cache
ARG BOLTZ2_HF_REVISION=6fdef46d763fee7fbb83ca5501ccceff43b85607
RUN set -eux; mkdir -p "$BOLTZ_CACHE"; cd "$BOLTZ_CACHE"; \
    for spec in \
      "boltz2_conf.ckpt 090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1" \
      "boltz2_aff.ckpt dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e" \
      "mols.tar 39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7"; do \
        set -- $spec; \
        curl -fL --retry 6 --retry-delay 10 -o "$1" \
          "https://huggingface.co/boltz-community/boltz-2/resolve/${BOLTZ2_HF_REVISION}/$1"; \
        echo "$2  $1" | sha256sum -c -; \
    done; \
    tar -xf mols.tar; \
    python3 -c "import boltz, pathlib; assert pathlib.Path('/opt/boltz-cache/mols').is_dir()"

# W&B is off (the training wrapper passes wandb=null); no stray process may reach the W&B API.
ENV WANDB_MODE=disabled HF_HUB_OFFLINE=1

# The job's uid has no /etc/passwd entry (the EKS cluster runs the pod as uid 1000), and importing boltz.main
# pulls in torch._dynamo, whose cache_dir_utils.default_cache_dir() calls getpass.getuser() -- which raises
# `KeyError: getpwuid(): uid not found: 1000` and kills `boltz predict` before any model work. getpass reads
# LOGNAME/USER/LNAME/USERNAME before it consults pwd, so naming the user here fixes it for ANY uid, and the
# explicit cache dirs mean nothing writes under a HOME that does not exist. Prediction on a root container
# (Modal) never hit this, which is why training passed while every prediction failed.
ENV USER=tamarind LOGNAME=tamarind HOME=/tmp \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    TRITON_CACHE_DIR=/tmp/triton

WORKDIR /app
COPY . /app
