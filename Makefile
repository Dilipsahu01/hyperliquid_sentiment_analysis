PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest

.PHONY: all quality phase1 phase2 phase3 test dm leadlag vr multtest bands

quality:
	$(PYTHON) -c "import json; from btc_pipeline.data_quality import run_all_data_quality_gates; res = run_all_data_quality_gates(strict=True); print(json.dumps(res, indent=2))"

phase1: quality
	PYTHONPATH=. $(PYTHON) scripts/run_phase1_upgrade.py

phase2: quality
	PYTHONPATH=. $(PYTHON) scripts/run_phase2_upgrade.py

phase3: phase2
	PYTHONPATH=. $(PYTHON) scripts/run_phase3_upgrade.py

dm:
	$(PYTHON) scripts/rerun_diebold_mariano_audit.py

leadlag:
	$(PYTHON) scripts/run_rebuilt_lead_lag_study.py

vr:
	$(PYTHON) scripts/run_variance_ratio_study.py

multtest:
	$(PYTHON) scripts/run_multiple_testing_audit.py

bands:
	$(PYTHON) scripts/walkforward_5m_band_evaluation.py

test:
	$(PYTEST) tests/

all: quality phase1 dm leadlag vr multtest bands test
