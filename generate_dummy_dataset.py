"""
generate_dummy_dataset.py
Creates 40 random images per class so you can test train.py immediately.
Delete this and replace with real images for actual use.
"""
import os
import numpy as np
import cv2

CLASSES = ["Biodegradable", "Non-biodegradable", "Recyclable", "Hazardous"]
COLORS  = [(34,139,34), (255,140,0), (30,144,255), (220,20,60)]  # distinct colours per class
N       = 40   # images per class

for cls, color in zip(CLASSES, COLORS):
    folder = os.path.join("dataset", cls)
    os.makedirs(folder, exist_ok=True)
    for i in range(N):
        img = np.full((128, 128, 3), color, dtype=np.uint8)
        # add noise so images aren't identical
        noise = np.random.randint(0, 60, (128, 128, 3), dtype=np.uint8)
        img = cv2.add(img, noise)
        cv2.imwrite(os.path.join(folder, f"{i:03d}.jpg"), img)
    print(f"Created {N} images → dataset/{cls}/")

print("\nDone! Now run: C:\\wai\\venv\\Scripts\\python.exe train.py")
