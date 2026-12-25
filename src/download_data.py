import os
import shutil
import kagglehub

def download_dataset():
    print("Downloading Crop Recommendation Dataset from Kaggle...")
    path = kagglehub.dataset_download("atharvaingle/crop-recommendation-dataset")
    
    os.makedirs("data", exist_ok=True)
    for file_name in os.listdir(path):
        if file_name.endswith(".csv"):
            src = os.path.join(path, file_name)
            dst = os.path.join("data", "crop_recommendation.csv")
            shutil.copy(src, dst)
            print(f"Dataset saved to: {dst}")
            return dst

if __name__ == "__main__":
    download_dataset()