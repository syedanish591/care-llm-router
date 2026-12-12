"""Start an A7 (text certification) stage as its own session that survives closing Terminal or the app that started it.
    python3 scripts/start_text_detached.py dev|fresh"""
import os, subprocess, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
stage = sys.argv[1] if len(sys.argv) > 1 else "dev"
script = {"dev": "research/9_text/run_dev.sh", "fresh": "research/9_text/run_fresh.sh"}[stage]
if subprocess.run(["pgrep", "-f", script], capture_output=True).stdout.strip():
    print("already running"); sys.exit(0)
cmd = "cd '%s' && exec caffeinate -i %s >> research/9_text/logs/%s.log 2>&1" % (root, script, stage)
subprocess.Popen(["/bin/bash", "-c", cmd], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                 stderr=subprocess.DEVNULL, close_fds=True)
print("started %s (detached)" % stage)
