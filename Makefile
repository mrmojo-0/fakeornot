.PHONY: setup check-env check-checkpoints check-dataset download-checkpoints smoke original-tests api

setup:
	python -m pip install --upgrade pip setuptools wheel
	pip install -r requirements.txt

check-env:
	python scripts/check_env.py

check-checkpoints:
	python scripts/check_checkpoints.py --category combined

check-dataset:
	python scripts/check_dataset.py --all

download-checkpoints:
	python scripts/download_checkpoints.py --all

smoke:
	python scripts/make_smoke_images.py
	python infer_image.py --image samples/smoke_room.png --category combined --device cpu --modules line_segment --line-extractor opencv --pretty

original-tests:
	python scripts/run_original_tests.py --all --category combined

api:
	uvicorn api.main:app --reload

