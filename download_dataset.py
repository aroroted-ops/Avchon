import os
import getpass
from pathlib import Path

def main():
    print("=== Kaggle Dataset Downloader ===")
    print("This script will download the Respiratory Sound Database from Kaggle.")
    
    # Check if credentials exist
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    
    has_creds = kaggle_json.exists() or (
        "KAGGLE_USERNAME" in os.environ and "KAGGLE_KEY" in os.environ
    )
    
    if not has_creds:
        print("\nKaggle credentials not found. Please provide your API token details.")
        print("(You can find this by going to Kaggle -> Settings -> Create New API Token)")
        username = input("Kaggle Username: ").strip()
        key = getpass.getpass("Kaggle Key: ").strip()
        
        os.environ["KAGGLE_USERNAME"] = username
        os.environ["KAGGLE_KEY"] = key
        print("Credentials set temporarily for this session.\n")
    else:
        print("\nFound existing Kaggle credentials.\n")

    print("Importing kaggle module...")
    import kaggle
    
    dataset = "vbookshelf/respiratory-sound-database"
    download_dir = "data"
    
    os.makedirs(download_dir, exist_ok=True)
    
    print(f"Downloading dataset '{dataset}' into '{download_dir}/'...")
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(dataset, path=download_dir, unzip=True)
    
    print("Download and extraction complete!")

if __name__ == "__main__":
    main()
