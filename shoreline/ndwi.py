# Minimal placeholder that demonstrates API; replace with real RS pipeline
import argparse, os, numpy as np
from PIL import Image

def example(out="data/processed/shoreline_example.png"):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # draw a synthetic shoreline as a sine curve over an image
    width, height = 640, 360
    img = np.zeros((height, width, 3), dtype=np.uint8)
    y = (height/2 + 40*np.sin(np.linspace(0, 6*np.pi, width))).astype(int)
    for x in range(width):
        img[y[x]:, x, :] = 180
        img[:y[x], x, :] = 50
    Image.fromarray(img).save(out)
    print(f"[OK] synthetic shoreline image -> {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", action="store_true")
    a = ap.parse_args()
    if a.example:
        example()
