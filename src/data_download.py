"""Dataset download helper.

This uses kagglehub. Before running, make sure you have Kaggle credentials configured.

Example:
    python src/data_download.py
"""

from pathlib import Path
import shutil
import kagglehub

from config import DATA_DIR


def main() -> None:
    dataset_ref = "shivamb/vehicle-claim-fraud-detection"
    download_path = Path(kagglehub.dataset_download(dataset_ref))
    print(f"Downloaded to: {download_path}")

    csv_files = list(download_path.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError("No CSV file found in downloaded dataset.")

    for csv_file in csv_files:
        destination = DATA_DIR / csv_file.name
        shutil.copy2(csv_file, destination)
        print(f"Copied: {csv_file.name} -> {destination}")

    print("Dataset is ready inside the data/ folder.")


if __name__ == "__main__":
    main()
