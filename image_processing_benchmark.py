
from time import perf_counter                         # Measure execution time
import matplotlib.pyplot as plt                       # Display images
from skimage import data, filters                     # Sample image and Sobel filter
from skimage.filters import gaussian                  # Gaussian smoothing
from skimage.util import img_as_float                 # Convert image to float

def benchmark(operation, image, repetitions=20):      # Measure average execution time
    operation(image)                                  # Warm-up
    start = perf_counter()
    for _ in range(repetitions): operation(image)     # Repeat operation
    return 1000 * (perf_counter() - start) / repetitions  # Average time in ms

def main():
    image = img_as_float(data.camera())               # Load 512x512 grayscale image
    smooth = gaussian(image, sigma=1.0)                # Apply Gaussian smoothing
    edges = filters.sobel(image)                      # Apply Sobel edge detection

    h, w = image.shape; pixels = h * w                 # Image dimensions and pixel count
    print("IMAGE PROCESSING BENCHMARK")
    print("-" * 35)
    print(f"Image size       : {w} x {h}")
    print(f"Number of pixels : {pixels:,}")
    print(f"Float64 memory   : {pixels*8/1024:.1f} KiB")
    print(f"Uint8 memory     : {pixels/1024:.1f} KiB")
    print(f"Gaussian time    : {benchmark(lambda x: gaussian(x, sigma=1.0), image):.3f} ms")
    print(f"Sobel time       : {benchmark(filters.sobel, image):.3f} ms")
    print("Note: Times depend on the computer and software.")

    fig, ax = plt.subplots(1, 3, figsize=(11, 4))     # Create 3 image panels
    for a, img, title in zip(ax, [image, smooth, edges],
                             ["Original", "Gaussian Smoothing", "Sobel Edges"]):
        a.imshow(img, cmap="gray"); a.set_title(title); a.axis("off")
    fig.tight_layout(); plt.show()                    # Adjust and display images

if __name__ == "__main__":
    main()                                             # Start program


