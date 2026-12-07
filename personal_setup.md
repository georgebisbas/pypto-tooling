# Personal Dev Setup (georgebisbas)

Personal git identity / fork values used across the `hw-native-sys/*` repos.

## Hardware access — the NPU boxes are queued

On `192.168.150.11` (`hng-atlas01`) and `192.168.150.12` (`hng-atlas02`) every card-touching
command must go through `task-submit`; `192.168.150.13` has no queue, and sim work never needs one.
Before anything else:

```bash
export PATH="$PATH:/var/lib/taskqueue/bin"
export TASKQUEUE_CONF=/var/lib/taskqueue/taskqueue.conf
task-submit --list        # must print your reserved cards; if it fails, STOP and report
```

Runbook: [`../pypto-3.0-notes/tools/npu-task-submit-runbook.md`](../pypto-3.0-notes/tools/npu-task-submit-runbook.md)
· container recipes: [`../../huawei-csl/pypto-docker/TASK_QUEUE.md`](../../huawei-csl/pypto-docker/TASK_QUEUE.md)
· benchmark-specific: [`../pypto-profiling/reports/npu-queue-runbook.md`](../pypto-profiling/reports/npu-queue-runbook.md).
The `task-submit/` directory in this repo is documentation only — the CLI is host-side.

## Docker dev images (pypto-docker) — preferred path

`pypto-docker`'s `.dev.` Dockerfiles bake your git identity + fork remote into
a ready-to-hack container automatically, with no manual `docker build
--build-arg ...` typing needed. One-time setup:

```bash
cd ../../huawei-csl/pypto-docker
cp scripts/dev-identity.env.example scripts/dev-identity.env
```

`scripts/dev-identity.env` (gitignored — not committed):

```bash
export GIT_USER_NAME="georgebisbas"
export GIT_USER_EMAIL="georgios.bismpas@h-partners.com"
export PYPTO_FORK_REMOTE_NAME="fork-gbisbas"
export PYPTO_FORK_REMOTE_URL="https://github.com/georgebisbas/pypto.git"
export SIMPLER_FORK_REMOTE_NAME="fork-gbisbas"
export SIMPLER_FORK_REMOTE_URL="https://github.com/georgebisbas/simpler.git"
```

Then, after the base images exist (`./scripts/build-npu-images.sh`):

```bash
./scripts/build-npu-dev-images.sh
```

`build-npu-dev-images.sh` sources `scripts/dev-identity.env` automatically —
see `../../huawei-csl/pypto-docker/README.md` → "Personal Dev Setup" for the full option
list. Run the resulting `pypto3-dev:cann9` / `simpler-dev:cann9` images with
the same `docker run` flags documented for the base cann9 images.

Inside the container (fork already fetched at build time):

```bash
cd ${PYPTO_DIR}   # or ${SIMPLER_DIR}
git checkout -b my-branch fork-gbisbas/some-remote-branch
pip install --no-build-isolation -e ".[dev]"   # only needed again after checkout
```

HCCL: the images define an `hccl-preload` shell function — run `hccl-preload`
before HCCL/distributed tests (it's a no-op until called, so it's safe for
VS Code attach). Manual equivalent if you ever need it outside a dev image:

```bash
export LD_PRELOAD=${CANN_HOME}/aarch64-linux/lib64/libhccl.so
```

## Manual setup (bare host checkouts, outside Docker)

Git identity:

```bash
git config --global user.name "georgebisbas"
git config --global user.email "georgios.bismpas@h-partners.com"
git config --global pull.rebase true
```

Fork remotes:

```bash
cd pypto
git remote add fork-gbisbas https://github.com/georgebisbas/pypto.git
git fetch fork-gbisbas

cd ../simpler
git remote add fork-gbisbas https://github.com/georgebisbas/simpler.git
git fetch fork-gbisbas
```

Sibling repo checkouts:

```bash
cd /opt/
git clone https://github.com/hw-native-sys/pypto-lib.git
git clone https://github.com/hw-native-sys/simpler.git
git clone https://github.com/hw-native-sys/pto-isa.git
git clone https://github.com/georgebisbas/pypto-tooling.git
git clone https://github.com/georgebisbas/pypto-profiling.git
git clone https://github.com/hw-native-sys/PTOAS
git clone https://github.com/georgebisbas/mcp-hw-native-sys
```

## Sanity checks

```bash
cd /opt/pypto
npu-smi info
python -c "import pypto; print('pypto ok')"
which ptoas; ptoas --version
```

## Rebuild after a local edit (bare checkout, not the `.dev.` images)

```bash
git pull
cmake --build build --parallel
pip install --no-build-isolation -e .
```
