import os
import shutil
import pandas as pd

meta = pd.read_csv("artifacts/split_metadata.csv", usecols=["image_path", "xml_path", "camera", "weather", "split"])
test = meta[meta.split == "test"].drop_duplicates("image_path")
picked = pd.concat([g.sample(1, random_state=7) for _, g in test.groupby(["camera", "weather"])])
os.makedirs("samples", exist_ok=True)
for r in picked.itertuples():
    stem = f"{r.camera}_{r.weather}_{os.path.basename(r.image_path)[:-4]}"
    shutil.copy(r.image_path, f"samples/{stem}.jpg")
    shutil.copy(r.xml_path, f"samples/{stem}.xml")
    print("saved", stem)
