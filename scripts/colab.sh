#!/usr/bin/env bash
# Move code and results between this repo and a Colab VM (needs the `colab` CLI).
#   scripts/colab.sh sync  <session>            copy the code to /content/proj on the VM
#   scripts/colab.sh fetch <session> <run-name> download /content/proj/runs/<run-name> into runs/
set -euo pipefail

usage() { sed -n '3,4p' "$0" | sed 's/^# *//'; exit 2; }
cmd="${1:-}"; session="${2:-}"
[[ -n "$cmd" && -n "$session" ]] || usage

cd "$(git rev-parse --show-toplevel)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

case "$cmd" in
  sync)
    # Tracked and new (not ignored) files only, so runs/, data/ and .venv/ stay behind.
    git ls-files -z --cached --others --exclude-standard -- bearing_rul '*.py' \
      | COPYFILE_DISABLE=1 tar -czf "$tmp/code.tgz" --null -T -
    colab upload -s "$session" "$tmp/code.tgz" /content/code.tgz
    printf '%s\n' \
      "import shutil, tarfile" \
      "shutil.rmtree('/content/proj', ignore_errors=True)" \
      "tarfile.open('/content/code.tgz').extractall('/content/proj', filter='data')" \
      "print('code synced to /content/proj')" \
      | colab exec -s "$session"
    ;;
  fetch)
    run="${3:-}"
    [[ "$run" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "run name must match [A-Za-z0-9._-]+" >&2; usage; }
    printf '%s\n' \
      "import tarfile" \
      "with tarfile.open('/content/run.tgz', 'w:gz') as t: t.add('/content/proj/runs/$run', arcname='$run')" \
      | colab exec -s "$session"
    colab download -s "$session" /content/run.tgz "$tmp/run.tgz"
    mkdir -p runs
    tar -xzf "$tmp/run.tgz" -C runs
    echo "downloaded to runs/$run"
    ;;
  *)
    usage
    ;;
esac
