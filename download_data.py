import urllib.request
import zipfile
import os
import shutil

url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
zip_path = "e:/PROJECT/ml-latest-small.zip"
extract_path = "e:/PROJECT/data_temp"
target_data_dir = "e:/PROJECT/data"

print("Downloading dataset from GroupLens...")
urllib.request.urlretrieve(url, zip_path)

print("Extracting dataset...")
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

print("Moving CSV files to data directory...")
os.makedirs(target_data_dir, exist_ok=True)
for file in ['movies.csv', 'ratings.csv', 'tags.csv']:
    src = os.path.join(extract_path, 'ml-latest-small', file)
    dst = os.path.join(target_data_dir, file)
    if os.path.exists(src):
        shutil.move(src, dst)

print("Cleaning up temporary files...")
os.remove(zip_path)
shutil.rmtree(extract_path)
print("Data setup complete!")
