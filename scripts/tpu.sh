#!/usr/bin/env bash
# Helper for the TPU VM.  Usage:
#   scripts/tpu.sh sync              # push port/ tests/ bench/ to ~/bench on the VM
#   scripts/tpu.sh run "<command>"   # run a command in ~/bench with the venv active
#   scripts/tpu.sh kill              # stop benchmark/parity processes
#   scripts/tpu.sh pull <remote> <local>
set -euo pipefail
TPU_NAME=${TPU_NAME:-trellis-v6e}
ZONE=${ZONE:-europe-west4-a}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ssh_() { gcloud compute tpus tpu-vm ssh "$TPU_NAME" --zone="$ZONE" --command="$1" 2> >(grep -v -E '^(SSH|Using ssh|Warning: Permanently)' >&2); }
case "$1" in
  sync)
    cd "$ROOT"
    COPYFILE_DISABLE=1 tar --no-xattrs --exclude='__pycache__' -czf - port tests bench scripts/tpu_setup.sh \
      | ssh_ "mkdir -p ~/bench && cd ~/bench && tar xzf - && echo synced" ;;
  setup)
    ssh_ "cd ~/bench && bash scripts/tpu_setup.sh" ;;
  run)
    ssh_ "set -e; export PATH=\$HOME/.local/bin:\$PATH; source ~/venv/bin/activate; if [ -r ~/hf_token ]; then export HF_TOKEN=\$(cat ~/hf_token); fi; export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4; cd ~/bench; $2" ;;
  kill)  # separate call: a pattern in the same command line would match (and kill) the ssh shell itself
    ssh_ "pkill -f '[r]un_bench.py|[p]arity.py'; echo killed" ;;
  pull)
    gcloud compute tpus tpu-vm scp --recurse "$TPU_NAME:$2" "$3" --zone="$ZONE" 2>/dev/null ;;
esac
