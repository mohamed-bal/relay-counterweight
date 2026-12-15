# Environment

`lock-cpu.txt` pins the packages of the environment in which the full default test suite passed on 2026-12-15 (Linux, Python 3.13.18, torch 2.15.0 run on CPU, transformers 5.21.0, numpy 2.5.3). CI installs it with Python 3.12, taking torch from the CPU wheel index.

    python -m pip install -r requirements/lock-cpu.txt
    python -m pip install -e . --no-deps

Phase 1 was also tested on Windows 11 with Python 3.12.10, torch 2.9.1+rocm7.2.1, transformers 5.21.0 and numpy 2.5.4.
