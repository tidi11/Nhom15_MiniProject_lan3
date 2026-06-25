from pathlib import Path

import src.regression as reg

TRAIN_PATH = Path("data/athlete_recovery_synthetic.csv")

# Link backup (Chỉ để test từng giai đoạn)
CLEAN_PATH = Path("data/athlete_recovery_clean.csv")
ENCODING_PATH = Path("data/athlete_recovery_encoded.csv")
OUTPUT_DIR = Path("outputs")


def main():
    # Test từng giai đoạn
    # Test feature engineering
    reg.run_regression_experiment(TRAIN_PATH, OUTPUT_DIR)

if __name__ == "__main__":
    main()
