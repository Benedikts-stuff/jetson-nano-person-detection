import json
import os
import tempfile
import unittest

from tests._helpers import ROOT  # noqa: F401
import make_person_indices

ANNOTATION = "<annotation><filename>{id}.jpg</filename>{objects}</annotation>"
OBJECT = "<object><name>{name}</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox></object>"


def write_voc(root, splits):
    voc = os.path.join(root, "VOCdevkit", "VOC2012")
    os.makedirs(os.path.join(voc, "Annotations"))
    os.makedirs(os.path.join(voc, "ImageSets", "Main"))
    for split, images in splits.items():
        with open(os.path.join(voc, "ImageSets", "Main", f"{split}.txt"), "w") as f:
            f.write("\n".join(image_id for image_id, _ in images) + "\n")
        for image_id, names in images:
            with open(os.path.join(voc, "Annotations", f"{image_id}.xml"), "w") as f:
                f.write(ANNOTATION.format(id=image_id, objects="".join(OBJECT.format(name=n) for n in names)))


class PersonIndicesTest(unittest.TestCase):
    def test_indices_follow_the_image_set_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_voc(tmp, {
                "train": [("a", ["dog"]), ("b", ["person", "car"]), ("c", ["person"]), ("d", [])],
                "val": [("e", ["person"]), ("f", ["bicycle", "bus"])],
            })
            result = make_person_indices.main(tmp)
            with open(os.path.join(tmp, "person_indices.json")) as f:
                self.assertEqual(json.load(f), result)
        self.assertEqual(result, {"train": [1, 2], "val": [0]})


if __name__ == "__main__":
    unittest.main()
