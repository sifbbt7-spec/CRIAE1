from pathlib import Path
import time, numpy as np, matplotlib.pyplot as plt, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from skimage import data, img_as_float32
from skimage.filters import gaussian
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

SEED, SIGMA, PATCH, EPOCHS, COUNT, BATCH, FEATURES, DEPTH = 7, 25/255, 40, 5, 300, 16, 32, 7
np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path("results_dncnn"); OUT.mkdir(exist_ok=True)

class Patches(Dataset):
    def __init__(self, image): self.image = image
    def __len__(self): return EPOCHS * COUNT
    def __getitem__(self, i):
        h, w = self.image.shape
        y, x = np.random.randint(0, h-PATCH+1), np.random.randint(0, w-PATCH+1)
        clean = self.image[y:y+PATCH, x:x+PATCH].copy()
        noisy = np.clip(clean + np.random.normal(0, SIGMA, clean.shape), 0, 1).astype(np.float32)
        return torch.from_numpy(noisy[None]), torch.from_numpy((noisy-clean)[None].astype(np.float32))

def build_model():
    layers = [nn.Conv2d(1, FEATURES, 3, padding=1), nn.ReLU(inplace=True)]
    for _ in range(DEPTH-2):
        layers += [nn.Conv2d(FEATURES, FEATURES, 3, padding=1, bias=False),
                   nn.BatchNorm2d(FEATURES), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers, nn.Conv2d(FEATURES, 1, 3, padding=1))

def score(ref, img):
    return psnr(ref, img, data_range=1), ssim(ref, img, data_range=1)

def main():
    clean = img_as_float32(data.camera())                   # Load original 512x512 image
    rng = np.random.default_rng(SEED+1)
    noisy = np.clip(clean + rng.normal(0, SIGMA, clean.shape), 0, 1).astype(np.float32)
    loader = DataLoader(Patches(clean), batch_size=BATCH, shuffle=True)
    model = build_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    start = time.perf_counter()

    for ep in range(EPOCHS):
        model.train(); total = 0
        for xb, nb in loader:
            xb, nb = xb.to(device), nb.to(device)
            loss = loss_fn(model(xb), nb)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()*xb.size(0)
        print(f"Epoch {ep+1}/{EPOCHS}: MSE={total/len(loader.dataset):.6f}")

    print(f"Training time: {time.perf_counter()-start:.1f}s | Device: {device}")
    model.eval()
    with torch.no_grad():
        noise_hat = model(torch.from_numpy(noisy[None,None]).to(device)).squeeze().cpu().numpy()

    denoised = np.clip(noisy-noise_hat, 0, 1)
    smooth = gaussian(noisy, sigma=1, preserve_range=True).astype(np.float32)

    for name, img in [("Noisy",noisy),("Gaussian",smooth),("DnCNN",denoised)]:
        p, s = score(clean, img)
        print(f"{name:10s} PSNR={p:.2f} dB | SSIM={s:.4f}")

    panels = [(clean,"Original"),(noisy,"Noisy"),(smooth,"Gaussian"),(denoised,"DnCNN")]
    fig, ax = plt.subplots(1,4,figsize=(14,4))
    for a,(img,title) in zip(ax,panels):
        a.imshow(img,cmap="gray",vmin=0,vmax=1); a.set_title(title); a.axis("off")
    fig.tight_layout(); fig.savefig(OUT/"denoising_comparison.png",dpi=200); plt.show()
    print("Saved:", (OUT/"denoising_comparison.png").resolve())

if __name__ == "__main__": main()
