import os
import zipfile
from kaggle.api.kaggle_api_extended import KaggleApi

# 1. Initialize and authenticate the API
api = KaggleApi()
api.authenticate()

# 2. Define the competition name and download path
competition_name = 'legaleval-extract' # Replace with your competition name
download_path = './kaggle_data'

# Create the directory if it doesn't exist
os.makedirs(download_path, exist_ok=True)

# 3. Download the competition files
print(f"Downloading data for {competition_name}...")
api.competition_download_files(competition_name, path=download_path)

# 4. Unzip the downloaded files (Kaggle usually downloads them as a .zip)
zip_file_path = os.path.join(download_path, f'{competition_name}.zip')

if os.path.exists(zip_file_path):
    print("Unzipping files...")
    with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
        zip_ref.extractall(download_path)
    
    # Optional: Remove the zip file after extraction to save space
    os.remove(zip_file_path)
    print("Unzipping complete and zip file removed.")
else:
    print("Files downloaded successfully (not zipped).")