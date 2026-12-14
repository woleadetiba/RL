import pickle
import os

file_path = "./data/Bike_NYC.pkl"

print("File size:",
      round(os.path.getsize(file_path) / (1024**3), 2),
      "GB")

with open(file_path, "rb") as f:
    data = pickle.load(f)

print("Data type:", type(data))

if isinstance(data, dict):
    print("Available keys:", data.keys())

    for key, value in data.items():
        print(
            key,
            type(value),
            getattr(value, "shape", None)
        )