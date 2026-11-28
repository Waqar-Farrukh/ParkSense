import json
import os
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

meta = pd.read_csv("artifacts/split_metadata.csv", usecols=["xml_path", "camera"]).drop_duplicates("xml_path")
layouts = {}
for cam, g in meta.groupby("camera"):
    per = {}
    for p in g.sample(min(80, len(g)), random_state=1).xml_path:
        for node in ET.parse(p).getroot().iter("space"):
            c = node.find("contour")
            if c is None:
                continue
            pts = [(float(q.attrib["x"]), float(q.attrib["y"])) for q in c.iter("point")]
            if len(pts) >= 3:
                per.setdefault(node.attrib.get("id"), []).append(pts)
    spaces, spreads = [], []
    for sid, polys in per.items():
        n_pts = max(set(map(len, polys)), key=list(map(len, polys)).count)
        arr = np.array([p for p in polys if len(p) == n_pts])
        if len(arr) < 0.5 * len(g.sample(min(80, len(g)), random_state=1)):
            continue
        med = np.median(arr, axis=0)
        spaces.append(np.rint(med).astype(int).tolist())
        spreads.append(float(np.abs(arr - med).mean()))
    layouts[cam] = {"size": [1280, 720], "spaces": spaces}
    print(cam, "spaces:", len(spaces), "| mean polygon spread (px):", round(float(np.mean(spreads)), 2), "| worst:", round(float(np.max(spreads)), 2))
os.makedirs("layouts", exist_ok=True)
json.dump(layouts, open("layouts/layouts.json", "w"))
print("Saved layouts/layouts.json. Spread near 0 means the camera never moved; large spread means the layout is unreliable.")
