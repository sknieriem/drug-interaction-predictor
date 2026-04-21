"""
Download TWOSIDES Dataset
Helper script for dataset acquisition
"""
import os
import urllib.request
from pathlib import Path
import config_drug as cfg

# TWOSIDES URLs (may need manual download if links are broken)
TWOSIDES_URL = "http://tatonetti.c2b2.columbia.edu/data/TWOSIDES/TWOSIDES.csv"
OFFSIDES_URL = "http://tatonetti.c2b2.columbia.edu/data/TWOSIDES/OFFSIDES.csv"

def download_file(url, output_path):
    """Download file with progress"""
    print(f"Downloading {url}...")
    print(f"  → {output_path}")
    
    try:
        urllib.request.urlretrieve(url, output_path)
        file_size = os.path.getsize(output_path) / 1024 / 1024
        print(f"  ✓ Downloaded ({file_size:.2f} MB)")
        return True
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False

def main():
    print("=" * 80)
    print("TWOSIDES DATASET DOWNLOAD")
    print("=" * 80)
    
    # Ensure raw data directory exists
    os.makedirs(cfg.RAW_DATA_DIR, exist_ok=True)
    
    # Download TWOSIDES
    success_twosides = download_file(TWOSIDES_URL, cfg.TWOSIDES_PATH)
    
    # Download OFFSIDES (optional)
    success_offsides = download_file(OFFSIDES_URL, cfg.OFFSIDES_PATH)
    
    print("\n" + "=" * 80)
    
    if success_twosides:
        print("✓ TWOSIDES downloaded successfully")
        print(f"\nNext step: python preprocess.py")
    else:
        print("✗ TWOSIDES download failed")
        print("\nManual download instructions:")
        print("1. Visit: http://tatonetti.c2b2.columbia.edu/data/TWOSIDES/")
        print(f"2. Download TWOSIDES.csv to: {cfg.TWOSIDES_PATH}")
        print("3. Then run: python preprocess.py")
        
        print("\nAlternative (Kaggle):")
        print("1. Visit: https://www.kaggle.com/datasets/joebeachcapital/drug-interaction")
        print("2. Download and extract to data/raw/")
        print("3. Update config_drug.py with correct paths")

if __name__ == "__main__":
    main()
