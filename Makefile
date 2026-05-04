.PHONY: test validate-hardcases run-hardcases-smoke score-hardcases-smoke run-hardcases-temporal-smoke score-hardcases-temporal-smoke run-hardcases-lite score-hardcases-lite

PYTHONPATH ?= src
PYTHON ?= .venv/bin/python
HARDCASES_MANIFEST ?= manifests/cases_v0.jsonl
HARDCASES_OUTPUTS ?= data/outputs/hardcases_v0_smoke
HARDCASES_TEMPORAL_OUTPUTS ?= data/outputs/hardcases_v0_temporal_smoke
HARDCASES_TEMPORAL_REPORT ?= data/reports/hardcases_v0_temporal_smoke
HARDCASES_LITE_OUTPUTS ?= data/outputs/hardcases_v0_lite
HARDCASES_LITE_REPORT ?= data/reports/hardcases_v0_lite

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -q

validate-hardcases:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m aerotrack_hardcases.cli validate-manifest --manifest $(HARDCASES_MANIFEST) --require-runnable-data

run-hardcases-smoke:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m aerotrack_hardcases.cli run-baselines --manifest $(HARDCASES_MANIFEST) --output-dir $(HARDCASES_OUTPUTS) --max-cases 40 --max-files 1 --max-times 1 --max-azimuth 64 --max-range 96

score-hardcases-smoke:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m aerotrack_hardcases.cli aggregate-results --manifest $(HARDCASES_MANIFEST) --outputs-root $(HARDCASES_OUTPUTS) --out-dir data/reports/hardcases_v0_smoke --leaderboard-split train

run-hardcases-temporal-smoke:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m aerotrack_hardcases.cli run-baselines --manifest $(HARDCASES_MANIFEST) --output-dir $(HARDCASES_TEMPORAL_OUTPUTS) --max-cases 40 --max-files 3 --max-times 3 --max-azimuth 64 --max-range 96

score-hardcases-temporal-smoke:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m aerotrack_hardcases.cli aggregate-results --manifest $(HARDCASES_MANIFEST) --outputs-root $(HARDCASES_TEMPORAL_OUTPUTS) --out-dir $(HARDCASES_TEMPORAL_REPORT) --leaderboard-split train

run-hardcases-lite:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m aerotrack_hardcases.cli run-baselines --manifest $(HARDCASES_MANIFEST) --output-dir $(HARDCASES_LITE_OUTPUTS) --max-files 1 --max-times 1 --max-azimuth 64 --max-range 96

score-hardcases-lite:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m aerotrack_hardcases.cli aggregate-results --manifest $(HARDCASES_MANIFEST) --outputs-root $(HARDCASES_LITE_OUTPUTS) --out-dir $(HARDCASES_LITE_REPORT) --leaderboard-split test
