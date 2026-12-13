#!/usr/bin/env bash
# Run the Apple GPU tests (.github/workflows/apple-gpu.yml) on this Mac.
#
# Usage: .github/scripts/run-apple-gpu-checks.sh [ref] [pytest -k expression]
#
# Starts the workflow at ref (default main), registers this Mac as a
# self-hosted runner for one job, and runs that job here; the runner removes
# itself when the job ends. The job's log, which names this Mac, is then kept
# in ~/.cache/lazy-apple-gpu-runner/logs and deleted from GitHub. Needs an
# Apple silicon Mac and gh, logged in to an account that administers the
# repository. The runner, a pinned release of GitHub's, is kept in
# ~/.cache/lazy-apple-gpu-runner.
set -euo pipefail

repo=biprateep/lazy-tfm
version=2.338.2
sha256=25a065af409ffa317ab4d5a3b614dd15fc9c40f2172bc1b35a1b1258e919a388
ref=${1:-main}
select=${2:-apple_gpu}

if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
  echo "error: the Apple GPU tests need an Apple silicon Mac" >&2
  exit 1
fi

dir=$HOME/.cache/lazy-apple-gpu-runner/$version
if [[ ! -x "$dir/run.sh" ]]; then
  mkdir -p "$dir"
  tarball=$dir/runner.tar.gz
  curl -fsSL -o "$tarball" "https://github.com/actions/runner/releases/download/v$version/actions-runner-osx-arm64-$version.tar.gz"
  echo "$sha256  $tarball" | shasum -a 256 -c -
  tar -xzf "$tarball" -C "$dir"
  rm "$tarball"
fi
cd "$dir"

# The runner takes the first queued job, which must be the one started here.
queued=$(gh run list --repo "$repo" --workflow apple-gpu.yml --status queued \
  --json databaseId --jq '.[].databaseId')
if [[ -n "$queued" ]]; then
  echo "error: runs of apple-gpu.yml are already queued: $queued;" \
    "cancel them with gh run cancel <id>" >&2
  exit 1
fi

# On any exit: a runner stopped before its job ends stays registered, so it
# is removed. The job's log names this Mac and its user's paths, so it is kept
# here and deleted from GitHub, which keeps the result and the annotations.
run=
clean_up() {
  if [[ -f .runner ]]; then
    ./config.sh remove --token "$(gh api -X POST \
      "repos/$repo/actions/runners/remove-token" --jq .token)" || true
  fi
  if [[ -n "$run" ]]; then
    if [[ "$(gh run view "$run" --repo "$repo" --json status --jq .status)" \
      != completed ]]; then
      gh run cancel "$run" --repo "$repo" > /dev/null || true
    fi
    gh run watch "$run" --repo "$repo" > /dev/null 2>&1 || true
    local log=$HOME/.cache/lazy-apple-gpu-runner/logs/$run.log
    mkdir -p "$(dirname "$log")"
    gh run view "$run" --repo "$repo" --log > "$log" || true
    gh api -X DELETE "repos/$repo/actions/runs/$run/logs" || true
    echo "The job's log is in $log."
  fi
}
trap clean_up EXIT

gh workflow run apple-gpu.yml --repo "$repo" --ref "$ref" -f select="$select"
for _ in {1..30}; do  # until the new run is listed
  sleep 2
  run=$(gh run list --repo "$repo" --workflow apple-gpu.yml --status queued \
    --limit 1 --json databaseId --jq '.[0].databaseId // empty')
  [[ -n "$run" ]] && break
done
if [[ -z "$run" ]]; then
  echo "error: the run of apple-gpu.yml started here is not listed" >&2
  exit 1
fi
./config.sh --unattended --ephemeral --replace \
  --url "https://github.com/$repo" --labels apple-gpu \
  --name "apple-gpu-$(date +%s)" \
  --token "$(gh api -X POST "repos/$repo/actions/runners/registration-token" \
    --jq .token)"
./run.sh
gh run watch "$run" --repo "$repo" > /dev/null || true
gh run view "$run" --repo "$repo" --exit-status
