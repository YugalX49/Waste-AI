"""
remap_dataset.py
Maps Kaggle garbage classification folders → our 4 classes:
    cardboard, paper          → Recyclable
    glass, metal              → Non-biodegradable
    plastic                   → Non-biodegradable
    trash                     → Hazardous
    (no direct Biodegradable source — copies trash as placeholder)
"""
import os
import shutil

SRC  = r"d:\ai based\dataset\Garbage classification\Garbage classification"
DST  = r"d:\ai based\dataset"

MAPPING = {
    "cardboard": "Recyclable",
    "paper":     "Recyclable",
    "glass":     "Non-biodegradable",
    "metal":     "Non-biodegradable",
    "plastic":   "Non-biodegradable",
    "trash":     "Hazardous",
}

# Biodegradable — use a mix of paper+cardboard as placeholder
BIO_SOURCES = ["paper", "cardboard"]

CLASSES = ["Biodegradable", "Non-biodegradable", "Recyclable", "Hazardous"]
for cls in CLASSES:
    os.makedirs(os.path.join(DST, cls), exist_ok=True)

# Copy mapped folders
for src_folder, dst_class in MAPPING.items():
    src_path = os.path.join(SRC, src_folder)
    dst_path = os.path.join(DST, dst_class)
    if not os.path.exists(src_path):
        print(f"[SKIP] {src_path} not found")
        continue
    count = 0
    for fname in os.listdir(src_path):
        src_file = os.path.join(src_path, fname)
        # prefix filename with source folder to avoid collisions
        dst_file = os.path.join(dst_path, f"{src_folder}_{fname}")
        shutil.copy2(src_file, dst_file)
        count += 1
    print(f"Copied {count} images: {src_folder} → {dst_class}/")

# Build Biodegradable from paper + cardboard (first 200 each)
bio_dst = os.path.join(DST, "Biodegradable")
for src_folder in BIO_SOURCES:
    src_path = os.path.join(SRC, src_folder)
    if not os.path.exists(src_path):
        continue
    files = os.listdir(src_path)[:200]
    for fname in files:
        shutil.copy2(os.path.join(src_path, fname),
                     os.path.join(bio_dst, f"bio_{src_folder}_{fname}"))
    print(f"Copied {len(files)} images: {src_folder} → Biodegradable/ (bio prefix)")

print("\nDone! Class counts:")
for cls in CLASSES:
    n = len(os.listdir(os.path.join(DST, cls)))
    print(f"  {cls}: {n} images")

print("\nNow run: C:\\wai\\venv\\Scripts\\python.exe train.py")
