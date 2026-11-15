.PHONY: test quick study audit report

test:
	python -m unittest discover -v
quick:
	python -m asian_options study --quick --output results/quick
study:
	python -m asian_options study
audit:
	python scripts/audit_versions.py
	python scripts/validate_results.py
report:
	python scripts/write_report.py
