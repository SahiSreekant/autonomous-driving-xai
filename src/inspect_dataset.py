from datasets import load_dataset

dataset = load_dataset(
    "dgural/bdd100k",
    split="train",
    streaming=True
)

sample = next(iter(dataset))

print("Dataset fields:", sample.keys())

for key, value in sample.items():
    print(key, ":", type(value))