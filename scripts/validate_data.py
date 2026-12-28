import argparse, json
from fraud_detection.data import validate_dataset
parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/raw/creditcard.csv")
args = parser.parse_args()
print(json.dumps(validate_dataset(args.data), indent=2))
