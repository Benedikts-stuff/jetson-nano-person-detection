"""Write data/person_indices.json: the VOC 2012 train/val images that contain a person.

VOCDataLoaderPerson (Util/dataloader.py) restricts the dataset to these indices.
The original file was provided by the course and is not part of this repository;
this script rebuilds an equivalent list from the VOC annotations (every image with
at least one 'person' object), so the subset may differ slightly from the one used
for the logged results.
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET


def person_indices(voc_root, image_set):
    """Positions (in ImageSets/Main/<image_set>.txt order, as torchvision's VOCDetection uses) of images with a person."""
    with open(os.path.join(voc_root, "ImageSets", "Main", f"{image_set}.txt")) as f:
        ids = [line.strip() for line in f if line.strip()]
    indices = []
    for i, image_id in enumerate(ids):
        root = ET.parse(os.path.join(voc_root, "Annotations", f"{image_id}.xml")).getroot()
        if any(obj.findtext("name") == "person" for obj in root.iter("object")):
            indices.append(i)
    return indices


def main(data_dir="data", output=None):
    voc_root = os.path.join(data_dir, "VOCdevkit", "VOC2012")
    result = {split: person_indices(voc_root, split) for split in ("train", "val")}
    output = output or os.path.join(data_dir, "person_indices.json")
    with open(output, "w") as f:
        json.dump(result, f)
    print(f"{output}: {len(result['train'])} train / {len(result['val'])} val images with a person")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", default="data", help="folder that contains VOCdevkit/VOC2012")
    p.add_argument("--output", default=None, help="default: <data-dir>/person_indices.json")
    a = p.parse_args()
    main(a.data_dir, a.output)
