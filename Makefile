# Linux/macOS/CI shortcuts. On Windows without `make`, run the `rlrd ...` lines directly.
CONFIGS  := baseline sparse settle   # baseline.yaml = the "default" reward variant
SEEDS    := 0 1 2

.PHONY: install test smoke train eval plot media diagnose all clean-smoke

install:
	pip install -e ".[dev]"

test:
	pytest -q

smoke:                     ## ~2k-step end-to-end run (what CI does)
	rlrd train --config configs/smoke.yaml --seeds 0 --overwrite
	rlrd eval --runs-dir smoke_runs --n-episodes 2 --out-dir smoke_results

train:                     ## full experiment: 3 variants x 3 seeds, 1M steps each
	for c in $(CONFIGS); do rlrd train --config configs/$$c.yaml --seeds $(SEEDS) || exit 1; done

eval:
	rlrd eval --n-episodes 100 --workers 6

plot:
	rlrd plot

media:
	rlrd media

diagnose:
	rlrd diagnose

all: train eval diagnose plot media

clean-smoke:
	rm -rf smoke_runs smoke_results
