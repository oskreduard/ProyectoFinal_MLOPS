train:
	python train.py

validate:
	python validate.py

score:
	python score.py --input data/obesity_samples.csv --output preds.csv