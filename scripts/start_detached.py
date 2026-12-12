"""Start the CARE fresh pipeline as its own session (survives closing Terminal and closing the app that started it)."""
import os, subprocess, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if subprocess.run(["pgrep", "-f", "run_fresh_pipeline.sh"], capture_output=True).stdout.strip():
    print("already running"); sys.exit(0)
cmd = "cd '%s' && exec caffeinate -i research/6_frozen/run_fresh_pipeline.sh >> research/6_frozen/logs/pipeline.log 2>&1" % root
subprocess.Popen(["/bin/bash", "-c", cmd], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
print("started (detached)")
