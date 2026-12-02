from pathlib import Path
from io import BytesIO
import importlib.util, csv, gc, requests, torch
from PIL import Image
from huggingface_hub import snapshot_download
torch.set_num_threads(1)
device = "cpu"
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)
print("BRAIN MRI CLASSIFICATION")
IMAGE_URL = input("Enter MRI image URL: ").strip()
if not IMAGE_URL.startswith(("http://", "https://")):
    raise ValueError("Invalid image URL")
# Download and save MRI image
response = requests.get(IMAGE_URL, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
response.raise_for_status()
image = Image.open(BytesIO(response.content)).convert("RGB")
image.save(results_dir / "brain_mri.jpg")
print("Image size:", image.size)
#Download and load trained ResNet50 model
model_dir = snapshot_download(repo_id="Purino/resnet50-brain-mri-tumor")
spec = importlib.util.spec_from_file_location("mri_inference", Path(model_dir) / "inference.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model, config = module.load_model(model_dir, device=device)
model.eval()
# Classify MRI image
prediction = module.predict(image, model, config)
best_class = prediction["label"]
confidence = prediction["confidence"] * 100
results = sorted(prediction["probabilities"].items(), key=lambda x: x[1], reverse=True)
#Display results
print("\nRANK  CATEGORY                 SCORE    PERCENTAGE")
for rank, (category, score) in enumerate(results, 1):
    print(f"{rank:<6}{category:<25}{score:<9.4f}{score*100:.2f}%")
print("\nFINAL PREDICTION:", best_class)
print(f"CONFIDENCE: {confidence:.2f}%")
# Save CSV results
csv_path = results_dir / "brain_tumor_predictions.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Rank", "Category", "Score", "Percentage (%)"])
    writer.writerows([[i, c, f"{s:.4f}", f"{s*100:.2f}"] for i, (c, s) in enumerate(results, 1)])
txt_path = results_dir / "brain_tumor_predictions.txt"
with open(txt_path, "w", encoding="utf-8") as f:
    f.write("BRAIN MRI CLASSIFICATION RESULTS\n")
    for i, (c, s) in enumerate(results, 1):
        f.write(f"{i}. {c}: {s:.4f} ({s*100:.2f}%)\n")
    f.write(f"\nFINAL PREDICTION: {best_class}\nCONFIDENCE: {confidence:.2f}%\n")
print("\nClassification completed!")
print("CSV:", csv_path, "\nTXT:", txt_path)
del model, image, prediction
gc.collect()
print("Memory released.")
