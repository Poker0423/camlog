#!/usr/bin/env bash
# Replay the GitHub CI on this machine (no Docker daemon, no GitHub token needed). See docs/CI.md.
#
#   scripts/ci_local.sh                   # every job, on HEAD + the uncommitted changes (= the next commit)
#   scripts/ci_local.sh --head            # committed HEAD only
#   scripts/ci_local.sh lint test:3.12    # some jobs: lint, test, test:<python>, changes, docker, release-dist,
#                                         # actionlint
#
# The job steps are not copied here: scripts/ci_local_render.py renders each job of .github/workflows/*.yml (and
# the Dockerfile) as bash, so the `run:` lines and pins are exactly CI's. This file stands in for the runner:
# a fresh clone per job, fresh virtualenvs for actions/setup-python, the Docker build replayed in a directory,
# and a `docker run` shim. Each job runs under `env -i` with a scratch HOME, so nothing of this shell's
# environment (CAMLOG_DATA_ROOT, a venv, caches) leaks in.
#
# Environment:
#   CAMLOG_CI_DIR   scratch directory; everything this script creates or deletes is inside it
#                   (default /mnt/qiankun/camlog/scratch/ci_venvs)
#   CAMLOG_CI_BASE  base commit of the `changes` job (default: the merge base of HEAD and main)
#   CAMLOG_CI_HOST_PYTHON  interpreter for the tool venv (default python3)
set -euo pipefail

CI_SELF=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")

ci_log() { printf '::: %s\n' "$*"; }
die() { printf 'ci_local: %s\n' "$*" >&2; exit 1; }

# rm -rf + mkdir, refused for any path outside the scratch directory
fresh_dir() {
    case "$1" in "$CI_DIR"/?*) ;; *) die "refusing to clear $1 (outside $CI_DIR)" ;; esac
    rm -rf -- "$1"
    mkdir -p -- "$1"
}

# ---------------------------------------------------------------------------------------------- runner stand-in
# Called by the rendered job scripts, which run under `env -i` with CI_* and GITHUB_* set by run_job.

ci_step() { ci_log "[$CI_JOB] step $1: $2"; }

# A `run:` step, as GitHub runs it: bash -e -o pipefail in the workspace.
ci_run() { (cd "$GITHUB_WORKSPACE" && bash --noprofile --norc -eo pipefail -c "$1"); }

# Path of a Python X.Y: the host's pythonX.Y if there is one, else one installed by uv into the scratch directory.
ci_find_python() {
    local ver=$1 py
    if py=$(PATH=/usr/local/bin:/usr/bin:/bin command -v "python$ver"); then
        echo "$py"
        return
    fi
    "$CI_TOOLS/bin/uv" python install --quiet "$ver" >&2
    UV_PYTHON_PREFERENCE=only-managed "$CI_TOOLS/bin/uv" python find --no-project "$ver"
}

_input() {  # _input <with-JSON> <key> [default]: one input of a `uses:` step
    "$CI_TOOLS/bin/python" -c 'import json, sys
v = json.loads(sys.argv[1]).get(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
print(str(v).lower() if isinstance(v, bool) else v)' "$@"
}

ci_uses() {
    local action=$1 with=$2
    case "$action" in
        actions/checkout)
            # a fresh clone of the source snapshot; fetch-depth as on GitHub (default 1, 0 = full history)
            local depth
            depth=$(_input "$with" fetch-depth 1)
            fresh_dir "$GITHUB_WORKSPACE"
            if [ "$depth" = 0 ]; then
                git clone --quiet --no-hardlinks "file://$CI_SRC" "$GITHUB_WORKSPACE"
            else
                git clone --quiet --depth "$depth" "file://$CI_SRC" "$GITHUB_WORKSPACE"
            fi
            git -C "$GITHUB_WORKSPACE" log -1 --format='checked out %h %s'
            ;;
        actions/setup-python)
            # a fresh venv of that Python; pip upgraded, as setup-python's interpreters ship a recent pip
            local ver py venv="$CI_JOB_DIR/venv"
            ver=$(_input "$with" python-version)
            [[ $ver =~ ^3\.[0-9]+$ ]] || die "setup-python: python-version '$ver' is not X.Y"
            py=$(ci_find_python "$ver")
            fresh_dir "$venv"
            "$py" -m venv "$venv"
            "$venv/bin/python" -m pip install --quiet --upgrade pip
            export PATH="$venv/bin:$PATH"
            echo "python: $(python --version) at $(command -v python) (from $py)"
            ;;
        actions/upload-artifact)
            echo "artifact '$(_input "$with" name)' not uploaded: it stays in the workspace ($(_input "$with" path))"
            ;;
        docker/setup-buildx-action)
            echo "no Docker here: the build-push step replays the Dockerfile in a directory instead"
            ;;
        docker/build-push-action)
            [ "$(_input "$with" push false)" = false ] || die "build-push-action with push: true is never replayed"
            [ "$(_input "$with" context .)" = . ] || die "only context: . is supported"
            ci_docker_build "$(_input "$with" tags)"
            ;;
        *) die "no local stand-in for $action" ;;
    esac
}

# ---------------------------------------------------------------------------------------------- Docker replay
# The Dockerfile's builder stage is replayed under $CI_IMG (container paths rewritten by the renderer), from the
# build context Docker would get (.dockerignore applied). It catches: a missing or docker-ignored COPY source, pins
# that do not resolve for the base image's Python, an install that fails, files the package needs at run time but
# the image lacks. It cannot catch what needs the real image: OS packages, the base image itself, file ownership.

ci_docker_build() {
    local tag=$1
    export CI_IMG="$CI_JOB_DIR/image"
    fresh_dir "$CI_IMG"
    "$CI_TOOLS/bin/python" "$CI_RENDER" context "$GITHUB_WORKSPACE" "$CI_IMG/context" > "$CI_JOB_DIR/context.txt"
    echo "build context: $(wc -l < "$CI_JOB_DIR/context.txt") files (list: $CI_JOB_DIR/context.txt)"
    "$CI_TOOLS/bin/python" "$CI_RENDER" dockerfile "$GITHUB_WORKSPACE/Dockerfile" --tag "$tag" > "$CI_JOB_DIR/build.sh"
    (cd "$GITHUB_WORKSPACE" && source "$CI_JOB_DIR/build.sh")
    # later `docker run` steps find the shim first on PATH
    mkdir -p "$CI_JOB_DIR/shims"
    printf '#!/usr/bin/env bash\nsource %q --lib\nci_docker_cli "$@"\n' "$CI_SELF" > "$CI_JOB_DIR/shims/docker"
    chmod +x "$CI_JOB_DIR/shims/docker"
    export PATH="$CI_JOB_DIR/shims:$PATH"
}

# FROM python:X.Y-slim: that Python as the stage's `python`, a container-like environment (HOME=/root, no CI vars)
ci_docker_from() {
    local base=$1 ver
    [[ $base =~ ^python:(3\.[0-9]+)-slim$ ]] || die "base image $base: only python:X.Y-slim can be replayed"
    ver=${BASH_REMATCH[1]}
    mkdir -p "$CI_IMG/base/bin" "$CI_IMG/root"
    ln -sfn "$(ci_find_python "$ver")" "$CI_IMG/base/bin/python"
    ln -sfn python "$CI_IMG/base/bin/python3"
    local keep=" CI_IMG CI_SELF CI_TOOLS CI_RENDER CI_JOB CI_JOB_DIR CI_DIR LANG LC_ALL TERM UV_CACHE_DIR \
UV_PYTHON_INSTALL_DIR http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY "
    local var
    for var in $(compgen -e); do [[ $keep == *" $var "* ]] || unset "$var"; done
    export HOME="$CI_IMG/root" PATH="$CI_IMG/base/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    ci_log "[$CI_JOB] FROM $base AS $2 (python $("$CI_IMG/base/bin/python" --version 2>&1 | cut -d' ' -f2))"
}

ci_docker_apt() {
    local pkg
    for pkg in "$@"; do
        command -v "$pkg" > /dev/null || die "apt-get install $pkg: not on this host, cannot replay"
    done
    ci_log "[$CI_JOB] RUN apt-get install $*: skipped (the host provides them)"
}

ci_docker_run() {
    ci_log "[$CI_JOB] RUN $1"
    /bin/sh -c "$1"
}

ci_docker_skip() { ci_log "[$CI_JOB] skipped: $1"; }

# COPY <src>... <dest> from the build context, with Docker's rules: a directory source copies its contents,
# several sources or a trailing slash make dest a directory.
ci_docker_copy() {
    local args=("$@") dest=${*: -1} src
    unset 'args[${#args[@]}-1]'
    ci_log "[$CI_JOB] COPY ${args[*]} $dest"
    if [ ${#args[@]} -gt 1 ] || [[ $dest == */ ]]; then mkdir -p "$dest"; fi
    for src in "${args[@]}"; do
        [ -e "$CI_IMG/context/$src" ] || die "COPY $src: not in the build context (missing, or excluded by .dockerignore)"
        if [ -d "$CI_IMG/context/$src" ]; then
            mkdir -p "$dest" && cp -a "$CI_IMG/context/$src/." "$dest/"
        elif [ -d "$dest" ]; then
            cp -a "$CI_IMG/context/$src" "$dest/"
        else
            mkdir -p "$(dirname "$dest")" && cp -a "$CI_IMG/context/$src" "$dest"
        fi
    done
}

# Record the final stage's run configuration for the `docker run` shim.
ci_docker_image() {
    local tag=$1 user=$3 workdir=${4//'${CI_IMG}'/$CI_IMG}
    [[ ${user%%:*} =~ ^(0|root)?$ ]] && die "image $tag runs as root (USER '$user')"
    {
        printf 'IMG_ROOT=%q\nIMG_USER=%q\nIMG_WORKDIR=%q\n' "$CI_IMG" "$user" "$workdir"
        printf 'IMG_ENTRYPOINT=(%s)\n' "$(_json_words "$5")"
        printf 'IMG_CMD=(%s)\n' "$(_json_words "$6")"
        printf 'IMG_ENV=(%s)\n' "$("$CI_TOOLS/bin/python" -c 'import json, shlex, sys
print(" ".join(shlex.quote(k + "=" + v) for k, v in json.loads(sys.argv[1])))' "$7")"
    } > "$CI_JOB_DIR/image-${tag//[^A-Za-z0-9_.-]/_}.sh"
    ci_log "[$CI_JOB] image $tag replayed under $CI_IMG (user $user, workdir $workdir)"
}

_json_words() {
    "$CI_TOOLS/bin/python" -c 'import json, shlex, sys; print(" ".join(map(shlex.quote, json.loads(sys.argv[1]))))' "$1"
}

# `docker run --rm [--entrypoint E] <tag> [args]` against a replayed image: the image's ENV only, its WORKDIR.
# `--entrypoint id` answers from the Dockerfile's USER (a directory has no user of its own).
ci_docker_cli() {
    [ "${1-}" = run ] || die "docker shim: only 'docker run' is supported, got: docker $*"
    shift
    local entry=() tag
    while [[ ${1-} == --* ]]; do
        case "$1" in
            --rm) shift ;;
            --entrypoint) entry=("$2"); shift 2 ;;
            *) die "docker shim: option $1 is not supported" ;;
        esac
    done
    tag=$1; shift
    local conf="$CI_JOB_DIR/image-${tag//[^A-Za-z0-9_.-]/_}.sh"
    [ -f "$conf" ] || die "docker shim: no image $tag was built in this job"
    # shellcheck disable=SC1090
    source "$conf"
    local argv
    if [ ${#entry[@]} -gt 0 ]; then
        argv=("${entry[@]}" "$@")      # an overridden entrypoint also drops the image's CMD, as in Docker
    elif [ $# -gt 0 ]; then
        argv=("${IMG_ENTRYPOINT[@]}" "$@")
    else
        argv=("${IMG_ENTRYPOINT[@]}" "${IMG_CMD[@]}")
    fi
    if [ "${argv[0]}" = id ]; then
        [ "${argv[*]:1}" = -u ] || die "docker shim: only 'id -u' is supported"
        echo "docker shim: uid from the Dockerfile's USER $IMG_USER (static)" >&2
        echo "${IMG_USER%%:*}"
        return
    fi
    local base_path="$IMG_ROOT/base/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" env=() kv
    for kv in "${IMG_ENV[@]}"; do
        kv=${kv//'${CI_IMG}'/$IMG_ROOT}
        env+=("${kv//'$PATH'/$base_path}")
    done
    mkdir -p "$IMG_ROOT/home/camlog"
    (cd "$IMG_WORKDIR" && env -i HOME="$IMG_ROOT/home/camlog" PATH="$base_path" LANG=C.UTF-8 "${env[@]}" "${argv[@]}")
}

# ---------------------------------------------------------------------------------------------- orchestration

[[ ${1-} == --lib ]] && return 0

REPO=$(cd "$(dirname "$CI_SELF")/.." && pwd)
CI_DIR=${CAMLOG_CI_DIR:-/mnt/qiankun/camlog/scratch/ci_venvs}
[[ $CI_DIR == /*/* ]] || die "CAMLOG_CI_DIR must be an absolute path below /, got '$CI_DIR'"
CI_TOOLS=$CI_DIR/tools
CI_SRC=$CI_DIR/src
CI_RENDER=$REPO/scripts/ci_local_render.py

head_only=false
jobs=()
for arg in "$@"; do
    case "$arg" in
        --head) head_only=true ;;
        -h|--help) sed -n '2,/^set -euo/p' "$CI_SELF" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
        lint|test|test:3.*|changes|docker|release-dist|actionlint) jobs+=("$arg") ;;
        *) die "unknown argument $arg (see --help)" ;;
    esac
done
[ ${#jobs[@]} -gt 0 ] || jobs=(lint test changes docker release-dist actionlint)

mkdir -p "$CI_DIR/cache" "$CI_DIR/home" "$CI_DIR/jobs"

# Tool venv (renderer's PyYAML, uv for the Pythons the host lacks, actionlint): reused across runs.
if [ ! -f "$CI_TOOLS/.complete" ]; then
    ci_log "tool venv: $CI_TOOLS"
    fresh_dir "$CI_TOOLS"
    "${CAMLOG_CI_HOST_PYTHON:-python3}" -m venv "$CI_TOOLS"
    PIP_CACHE_DIR=$CI_DIR/cache/pip "$CI_TOOLS/bin/python" -m pip install --quiet --upgrade pip
    PIP_CACHE_DIR=$CI_DIR/cache/pip "$CI_TOOLS/bin/python" -m pip install --quiet pyyaml uv actionlint-py shellcheck-py
    touch "$CI_TOOLS/.complete"
fi

# Source snapshot: a clone of HEAD, plus (without --head) one commit holding the tracked changes and the
# untracked, not ignored files, i.e. what the next commit of the working tree will contain.
ci_log "source snapshot: $CI_SRC"
fresh_dir "$CI_SRC"
git clone --quiet --no-hardlinks "$REPO" "$CI_SRC"
if ! $head_only; then
    git -C "$REPO" diff --binary HEAD | git -C "$CI_SRC" apply --index --allow-empty
    git -C "$REPO" ls-files -z --others --exclude-standard | (cd "$REPO" && tar --null -T - -cf -) | tar -xf - -C "$CI_SRC"
    git -C "$CI_SRC" add -A
    if ! git -C "$CI_SRC" diff --cached --quiet; then
        git -C "$CI_SRC" -c user.name=ci_local -c user.email=ci-local@example.com commit --quiet -m "ci_local: uncommitted changes"
    fi
fi
git -C "$CI_SRC" log -1 --format='::: snapshot %h %s'

base=${CAMLOG_CI_BASE:-$(git -C "$REPO" merge-base HEAD main 2>/dev/null || true)}
version=$("$CI_TOOLS/bin/python" -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["project"]["version"])' "$CI_SRC/pyproject.toml")

results=()
failed=0

# run_job <label> <workflow> <job> [renderer args...]
run_job() {
    local label=$1 workflow=$2 job=$3
    shift 3
    local dir="$CI_DIR/jobs/${label//:/-}"
    fresh_dir "$dir"
    mkdir -p "$dir/tmp"
    if ! "$CI_TOOLS/bin/python" "$CI_RENDER" job "$CI_SRC/.github/workflows/$workflow" "$job" "$@" > "$dir/job.sh"; then
        results+=("FAIL  $label (cannot render $workflow:$job)"); failed=1; return
    fi
    local env=(HOME="$CI_DIR/home" PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 LC_ALL=C.UTF-8 TERM=dumb
               CI=true GITHUB_ACTIONS=true RUNNER_OS=Linux RUNNER_TEMP="$dir/tmp" GITHUB_WORKSPACE="$dir/work"
               GITHUB_OUTPUT="$dir/output" GITHUB_STEP_SUMMARY="$dir/summary.md" GITHUB_EVENT_NAME=push
               GITHUB_REF_NAME="${CI_REF_NAME:-main}" GITHUB_REPOSITORY=local/camlog
               PIP_CACHE_DIR="$CI_DIR/cache/pip" UV_CACHE_DIR="$CI_DIR/cache/uv"
               UV_PYTHON_INSTALL_DIR="$CI_DIR/python" CI_DIR="$CI_DIR" CI_SELF="$CI_SELF" CI_TOOLS="$CI_TOOLS"
               CI_SRC="$CI_SRC" CI_RENDER="$CI_RENDER" CI_JOB="$label" CI_JOB_DIR="$dir")
    local var
    for var in http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY; do
        [ -n "${!var-}" ] && env+=("$var=${!var}")
    done
    ci_log "job $label ($workflow:$job $*) -> log $dir/log.txt"
    local start=$SECONDS rc=0
    env -i "${env[@]}" bash --noprofile --norc -c 'set -euo pipefail; source "$1" --lib; source "$2"' \
        _ "$CI_SELF" "$dir/job.sh" > "$dir/log.txt" 2>&1 || rc=$?
    grep '^::: ' "$dir/log.txt" || true
    if [ $rc -eq 0 ]; then
        results+=("ok    $label ($((SECONDS - start)) s)")
    else
        results+=("FAIL  $label ($((SECONDS - start)) s, exit $rc; $dir/log.txt)")
        failed=1
        echo "----- last 40 lines of $dir/log.txt"
        tail -n 40 "$dir/log.txt"
        echo "-----"
    fi
}

for j in "${jobs[@]}"; do
    case "$j" in
        lint) run_job lint ci.yml lint ;;
        test|test:*)
            i=0
            while IFS= read -r entry; do
                py=${entry#python=}; py=${py%%,*}
                if [ "$j" = test ] || [ "$j" = "test:$py" ]; then run_job "test:$py" ci.yml test --matrix $i; fi
                i=$((i + 1))
            done < <("$CI_TOOLS/bin/python" "$CI_RENDER" matrix "$CI_SRC/.github/workflows/ci.yml" test)
            ;;
        changes)
            # on a push GitHub diffs against the previous push; locally: against the merge base with main
            run_job changes ci.yml changes --github "event.before=$base" --github event.pull_request.base.sha=
            ci_log "changes: $(cat "$CI_DIR/jobs/changes/output" 2>/dev/null || echo 'no output') (base ${base:-none});" \
                "the docker job below runs regardless"
            ;;
        docker) run_job docker ci.yml docker ;;
        release-dist) CI_REF_NAME="v$version" run_job release-dist release.yml dist ;;
        actionlint)
            # not a CI job: the workflow syntax check of `make lint-ci`, worth running since nobody sees Actions
            dir="$CI_DIR/jobs/actionlint"
            fresh_dir "$dir"
            git clone --quiet --depth 1 "file://$CI_SRC" "$dir/work"
            if (cd "$dir/work" && PATH="$CI_TOOLS/bin:/usr/bin:/bin" actionlint) > "$dir/log.txt" 2>&1; then
                results+=("ok    actionlint")
            else
                results+=("FAIL  actionlint ($dir/log.txt)"); failed=1; cat "$dir/log.txt"
            fi
            ;;
    esac
done

echo
ci_log "summary (snapshot $(git -C "$CI_SRC" log -1 --format=%h), scratch $CI_DIR)"
printf '    %s\n' "${results[@]}"
exit $failed
