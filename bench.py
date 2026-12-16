"""Single-process run measurements, one child per invocation."""
from pathlib import Path
import json
import resource
import subprocess
import sys
import time


def measure(command, output=None):
    start = time.monotonic()
    if output is None:
        subprocess.run(command, check=True)
    else:
        with Path(output).open('wb') as dst:
            subprocess.run(command, check=True, stdout=dst)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    scale = 1 if sys.platform == 'darwin' else 1024
    log = dict(command=command, wall_sec=round(time.monotonic()-start, 3),
               max_child_rss_bytes=usage.ru_maxrss * scale)
    print(json.dumps(log), file=sys.stderr, flush=True)
    return log


if __name__ == '__main__':
    measure(sys.argv[1:])
