import os
from datasets import load_dataset

# Create output folder
os.makedirs("data/bird", exist_ok=True)

print(" Downloading BIRD dataset from Hugging Face...")

# Load the filtered BIRD training dataset
dataset = load_dataset("birdsql/bird23-train-filtered")


# Save on local disk
dataset.save_to_disk("data/bird")

print("Dataset setup complete!")