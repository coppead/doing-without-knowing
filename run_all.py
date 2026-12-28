#!/usr/bin/env python3
"""
run_all.py: re-runs every analysis that this package can run, in a valid order, and then compares each regenerated
result with the copy that came with the package (check_outputs.py).

    python3 run_all.py                # everything
    python3 run_all.py --jobs=4       # at most 4 processes at a time (default: number of CPUs, at most 16)
    python3 run_all.py --from=12      # start at step 12 (the steps are numbered in the listing it prints)

Before the first command it copies data/ to data_reference/, which check_outputs.py uses as the reference.

Not run here, on purpose:
  fetch_hn.py, clean_hn.py, fetch_reddit.py,               collection from the public sources (network)
  fetch_r2_story_titles.py
  analyze_credit_llm.py                                    re-labeling with the local language model (needs Ollama)
  sample_A6_kappa.py, sample_r2_*.py                       they would overwrite the workbooks that were coded by hand
  analyze_r2_parse.py reddit                               needs the Reddit posts, which are not redistributed
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
PY = sys.executable
NOIH = "--drop-only=indie hacker"
READERS = ("acordo", "cod1", "leitor2", "adverso", "favoravel")
CT = "analyze_control_tool.py"

# (title, [commands that may run side by side]); a command is the argument list after the interpreter
STEPS = [
    ("Networks with the control node, Hacker News (S1.2 to S1.6, S2, S6.3): ten runs",
     [[CT, "hn"], [CT, "hn", "--wideprep"],
      [CT, "hn", "--pos-end=2024-12-31", "--tag=early"], [CT, "hn", "--pos-start=2025-01-01", "--tag=late"],
      [CT, "hn", "--wideprep", "--pos-start=2025-01-01", "--tag=late"],
      [CT, "hn", NOIH, "--tag=noih"], [CT, "hn", "--wideprep", NOIH, "--tag=noih"],
      [CT, "hn", "--pos-end=2024-12-31", NOIH, "--tag=early_noih"],
      [CT, "hn", "--pos-start=2025-01-01", NOIH, "--tag=late_noih"],
      [CT, "hn", "--wideprep", "--pos-start=2025-01-01", NOIH, "--tag=late_noih"]]),
    ("Networks with the control node, Reddit (S2.7): three runs, from the per-document extraction",
     [[CT, "reddit"], [CT, "reddit", "--wideprep"], [CT, "reddit", "--fullpre"]]),
    ("Verb tables (S2)", [["make_table_A3.py"]]),
    ("Robustness to the weakest marker (S6.3)", [["analyze_A10_robustness.py"]]),
    ("Quarterly series, segmented regression, authors (Figure 3, S3, S4.1)",
     [["analyze_timing_users.py", "hn"], ["analyze_timing_users.py", "reddit"]]),
    ("Veterans and newcomers (Section 4.2, S4.2)", [["analyze_veterans.py"]]),
    ("Credit summary (S5.1 to S5.4)", [["analyze_credit_summary.py"]]),
    ("Table 1", [["make_table1.py"]]),
    ("Launch without the craft (Section 4.3, S5.5)", [["analyze_launch_nocraft.py"]]),
    ("Precision of the nine-marker filter and the draw of its sample (S6.1)", [["analyze_A10_filter.py"], ["sample_A10_filter.py"]]),
    ("Agreement between the model and the coder (S6.2)", [["analyze_A6_kappa.py"]]),
    ("Parse for S7 to S9, Hacker News", [["analyze_r2_parse.py", "hn"], ["analyze_r2_parse.py", "hn", "--variant=sens"]]),
    ("Networks of S7 to S9, Hacker News", [["analyze_r2_networks.py", "hn", "--jobs={jobs}"]]),
    ("Networks of S7 to S9, Reddit, from the per-document extraction", [["analyze_r2_networks.py", "reddit", "--jobs={jobs}"]]),
    ("Act-level comparison (Figure 4, S7.4, S9.5 to S9.8)", [["analyze_r2_acts.py"]]),
    ("Agreement between the two readers (S6.4, S8.3, S9.1)", [["analyze_r2_agreement.py", "kappa"]]),
    ("Label sets from the two readings (S9.9)", [["analyze_r2_readers.py", "rotulos"]]),
    ("Precision, recall, and networks with confirmed acts (S9.1, S9.2): five label sets",
     [["analyze_r2_validation.py", f"--labels={r}"] for r in READERS]),
    ("Confirmed acts by instrument, null model for the self (S2.8, S9.2, S9.3, S9.8): five label sets",
     [["analyze_r2_extras.py", f"--labels={r}"] for r in READERS]),
    ("Results under each reader (Table S9.8)", [["analyze_r2_readers.py", "tabela"]]),
    ("Figures 2 to 5", [["make_figures_r2.py"], ["make_figures_revision.py"], ["make_figure4.py"]]),
    ("Numbers quoted in the text and stored in no other result file", [["text_numbers.py"]]),
]


def main():
    arg = lambda k, v: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), v)
    jobs, first = int(arg("jobs", min(os.cpu_count() or 4, 16))), int(arg("from", 1))
    ref = HERE / "data_reference"
    if not ref.exists():
        shutil.copytree(HERE / "data", ref)
        print(f"reference copy of the results: {ref.name}/")
    (HERE / "figuras").mkdir(exist_ok=True)
    (HERE / "logs").mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    t0 = time.time()
    for n, (title, cmds) in enumerate(STEPS, 1):
        if n < first:
            continue
        print(f"[{n:2d}/{len(STEPS)}] {title}", flush=True)
        pending, running, failed = list(cmds), [], []
        while pending or running:
            while pending and len(running) < jobs:
                c = [x.format(jobs=jobs) for x in pending.pop(0)]
                name = "_".join(x.strip("-").replace("=", "-").replace(" ", "-") for x in c).replace(".py", "")
                log = (HERE / "logs" / f"{n:02d}_{name}.log").open("w")
                running.append((subprocess.Popen([PY, "-u"] + c, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, env=env),
                                c, log, time.time()))
            time.sleep(0.5)
            for item in list(running):
                p, c, log, t = item
                if p.poll() is not None:
                    running.remove(item)
                    log.close()
                    print(f"        {'ok    ' if p.returncode == 0 else 'FAILED'} {time.time() - t:6.0f}s  python3 {' '.join(c)}", flush=True)
                    if p.returncode:
                        failed.append(log.name)
        if failed:
            sys.exit(f"stopped at step {n}; see {', '.join(failed)}")
    print(f"all steps done in {(time.time() - t0) / 60:.0f} min; comparing with the reference\n", flush=True)
    sys.exit(subprocess.call([PY, str(HERE / "check_outputs.py")], cwd=HERE))


if __name__ == "__main__":
    main()
