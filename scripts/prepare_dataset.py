import os, re, tarfile, urllib.request, xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import pandas as pd
from tqdm import tqdm

def download_pklot(data_dir="data"):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "PKLot.tar.gz"
    if not archive.exists():
        urls = [
            "http://www.inf.ufpr.br/vri/databases/PKLot.tar.gz",
            "https://huggingface.co/datasets/teenygrad/pklot/resolve/main/PKLot.tar.gz"
        ]
        last_error = None
        for url in urls:
            try:
                print("Downloading:", url)
                urllib.request.urlretrieve(url, archive)
                if archive.stat().st_size > 100_000_000:
                    break
            except Exception as e:
                last_error = e
                if archive.exists():
                    archive.unlink()
        else:
            raise RuntimeError(f"Could not download PKLot. Last error: {last_error}")
    return archive

def safe_extract(archive, destination="data"):
    destination = Path(destination)
    with tarfile.open(archive, "r:gz") as tar:
        root = destination.resolve()
        for member in tar.getmembers():
            target = (destination / member.name).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError("Unsafe path in archive")
        tar.extractall(destination)
    return destination

def _find_attr(node, names):
    for key in names:
        if key in node.attrib:
            return node.attrib[key]
    return None

def parse_spaces(xml_path):
    """
    Parse PKLot XML robustly. Original XML stores each space with occupied flag
    and either contour points or a rotated rectangle. Contour is preferred.
    """
    root = ET.parse(xml_path).getroot()
    results = []
    for node in root.iter():
        occupied = _find_attr(node, ["occupied", "isOccupied"])
        if occupied is None:
            continue
        
        if not any(child.tag.lower() in ("contour", "rotatedrect", "rotatedrectangle") for child in list(node)):
            continue
        label = str(occupied).strip().lower()
        if label in ("1", "true", "yes", "occupied"):
            y = 1
        elif label in ("0", "false", "no", "vacant", "not occupied"):
            y = 0
        else:
            continue

        points = []
        contour = next((c for c in list(node) if c.tag.lower() == "contour"), None)
        if contour is not None:
            for p in contour.iter():
                if p is contour:
                    continue
                x = _find_attr(p, ["x"])
                yy = _find_attr(p, ["y"])
                if x is not None and yy is not None:
                    try: points.append((float(x), float(yy)))
                    except ValueError: pass

        if len(points) < 3:
            
            
            rr = next((c for c in list(node) if c.tag.lower() in ("rotatedrect", "rotatedrectangle")), None)
            if rr is not None:
                center = next((c for c in rr.iter() if c.tag.lower() == "center"), None)
                size = next((c for c in rr.iter() if c.tag.lower() == "size"), None)
                if center is not None and size is not None:
                    try:
                        cx, cy = float(center.attrib["x"]), float(center.attrib["y"])
                        w, h = float(size.attrib["width"]), float(size.attrib["height"])
                        points = [(cx-w/2,cy-h/2),(cx+w/2,cy-h/2),(cx+w/2,cy+h/2),(cx-w/2,cy+h/2)]
                    except Exception:
                        points = []
        if len(points) >= 3:
            results.append({"polygon": points, "label": y})
    return results

def discover_pairs(root):
    root = Path(root)
    pairs = []
    for xml in root.rglob("*.xml"):
        
        candidates = [xml.with_suffix(".jpg"), xml.with_suffix(".jpeg"), xml.with_suffix(".png")]
        img = next((p for p in candidates if p.exists()), None)
        if img:
            pairs.append((img, xml))
    
    return sorted(pairs)

def crop_polygon(image, polygon, size=(96,96)):
    h, w = image.shape[:2]
    pts = [(int(round(x)), int(round(y))) for x,y in polygon]
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    x1, x2 = max(0,min(xs)), min(w,max(xs))
    y1, y2 = max(0,min(ys)), min(h,max(ys))
    if x2-x1 < 4 or y2-y1 < 4:
        return None
    crop = image[y1:y2, x1:x2]
    if crop.size == 0: return None
    
    local = [(x-x1,y-y1) for x,y in pts]
    mask = __import__("numpy").zeros(crop.shape[:2], dtype="uint8")
    cv2.fillPoly(mask, [__import__("numpy").array(local,dtype="int32")], 255)
    masked = cv2.bitwise_and(crop,crop,mask=mask)
    return cv2.resize(masked,size,interpolation=cv2.INTER_AREA)

def prepare_dataset(dataset_root, output_dir="artifacts", image_size=96):
    import numpy as np
    out = Path(output_dir); crops_dir = out/"crops"
    crops_dir.mkdir(parents=True,exist_ok=True)
    rows=[]
    pairs=discover_pairs(dataset_root)
    print("Image/XML pairs found:",len(pairs))
    for img_path,xml_path in tqdm(pairs):
        image=cv2.imread(str(img_path))
        if image is None: continue
        spaces=parse_spaces(xml_path)
        
        rel=img_path.relative_to(dataset_root)
        parts=rel.parts
        camera=parts[0] if len(parts)>=4 else "unknown"
        weather=parts[1] if len(parts)>=4 else "unknown"
        date=parts[2] if len(parts)>=4 else "unknown"
        group=f"{camera}_{weather}_{date}"
        for idx,space in enumerate(spaces):
            crop=crop_polygon(image,space["polygon"],(image_size,image_size))
            if crop is None: continue
            crop_id=f"{len(rows):08d}.jpg"
            target=crops_dir/crop_id
            cv2.imwrite(str(target),crop)
            rows.append({
                "crop_path":str(target),
                "label":int(space["label"]),
                "image_path":str(img_path),
                "xml_path":str(xml_path),
                "space_index":idx,
                "camera":camera,
                "weather":weather,
                "date":date,
                "group":group
            })
    df=pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No parking-space crops were created. Inspect the extracted PKLot XML layout.")
    df.to_csv(out/"all_crops.csv",index=False)
    print("Crops:",len(df)," vacant:",int((df.label==0).sum())," occupied:",int((df.label==1).sum()))
    return df
