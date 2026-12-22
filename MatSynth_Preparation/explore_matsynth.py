
from datasets import load_dataset
from pathlib import Path
import json

# Create output folder
output_dir = Path("sample_material")
output_dir.mkdir(exist_ok=True)

print("Connecting to MatSynth...")

# Load only streamed training samples
dataset = load_dataset(
    "gvecchio/MatSynth",
    split="train",
    streaming=True
)

# Get one material
sample = next(iter(dataset))

print("Material name:", sample["name"])
print("Available fields:", list(sample.keys()))

# Save metadata
with open(output_dir / "metadata.json", "w") as f:
    json.dump(
        sample["metadata"],
        f,
        indent=4,
        default=str
    )

# Save the material maps
map_names = [
    "basecolor",
    "diffuse",
    "normal",
    "roughness",
    "specular",
    "metallic",
    "height"
]

for name in map_names:
    image = sample.get(name)

    if image is not None:
        image.save(output_dir / f"{name}.png")
        print("Saved:", name, image.size)

print("Finished! Check the sample_material folder.")
