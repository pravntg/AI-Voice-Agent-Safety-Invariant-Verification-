.PHONY: run test benchmark maritime shadow ui docker-run

run:
	python -m pytest -k "not 100k"
	python -m src.cli run --policy fintech --calls 100000 --seed 42

maritime:
	python -m pytest -k "not 100k"
	python -m src.cli run --policy maritime --calls 100000 --seed 42

shadow:
	python -m src.cli shadow --policy fintech
	python -m src.cli shadow --policy maritime

ui:
	python -m src.cli serve --host 127.0.0.1 --port 8000

test:
	python -m pytest

benchmark:
	python -m src.cli run --policy fintech --calls 100000 --seed 42

docker-run:
	docker build -t yubi-voice-audit:1.1.0 .
	docker run --rm yubi-voice-audit:1.1.0
