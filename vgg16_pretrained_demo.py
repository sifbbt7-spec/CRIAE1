
from pathlib import Path
from urllib.request import urlretrieve
import torch
from PIL import Image
from torchvision.models import vgg16, VGG16_Weights

weights = VGG16_Weights.DEFAULT                         # Load pretrained model weights
preprocess = weights.transforms()                       # Prepare image for VGG-16
categories = weights.meta["categories"]                 # Get 1000 ImageNet classes

print("Loading VGG-16...")
model = vgg16(weights=weights).eval()                    # Load model in evaluation mode

path = Path("vgg16_sample_dog.jpg")                      # Image filename
url = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"
if not path.exists(): urlretrieve(url, path)             # Download image if missing

image = Image.open(path).convert("RGB")                  # Open image in RGB format
batch = preprocess(image).unsqueeze(0)                   # Resize, normalize and add batch dimension

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, batch = model.to(device), batch.to(device)        # Move model and image to CPU or GPU
print("Device:", device, "| Input shape:", tuple(batch.shape))

with torch.inference_mode():                             # Disable gradient calculations
    scores = torch.softmax(model(batch)[0], dim=0)       # Calculate class scores
    values, indices = torch.topk(scores, k=5)            # Select top 5 predictions

print("\nTop-five predictions:")
for rank, (score, index) in enumerate(zip(values.cpu().tolist(), indices.cpu().tolist()), 1):
    print(f"{rank}. {categories[index]}: {score:.4f}")  # Display class and score
