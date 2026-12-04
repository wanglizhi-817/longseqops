.PHONY: test benchmark

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -v

benchmark:
	PYTHONPATH=src python3 -m longseqops benchmark --cache-dir artifacts/cache --out-dir artifacts/movielens-100k-itemknn
