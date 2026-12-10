#!/bin/bash
# Wait until no run_campaign process is left on this machine, then start run_local_llm.sh
# with the given experiments. Lets one machine take over a problem after it finishes another.
cd "$(dirname "$0")/.."
until [ "$(pgrep -fc '^.venv/bin/python -m resource_allocation')" = 0 ]; do sleep 30; done
exec hpc/run_local_llm.sh "$@"
