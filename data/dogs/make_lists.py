"""Build the txt lists for Stanford Dogs from the official split files.

    python data/dogs/make_lists.py /path/to/stanford_dogs

Writes train.txt / val.txt (official train / test split, original order, which is
class-sorted), all.txt and classes.txt next to this script. Lines are
"<breed_dir>/<image>.jpg,<label>" relative to <root>/Images; labels are the official
1..120 shifted to 0..119.
"""
import os
import sys

import scipy.io as sio

root = sys.argv[1]
out_dir = os.path.dirname(os.path.abspath(__file__))

classes = {}
lines = {}
for split, mat in [("train", "train_list.mat"), ("val", "test_list.mat")]:
    m = sio.loadmat(os.path.join(root, mat))
    files = [str(x[0][0]) for x in m["file_list"]]
    labels = [int(x[0]) - 1 for x in m["labels"]]
    for f, l in zip(files, labels):
        assert os.path.isfile(os.path.join(root, "Images", f)), f
        breed = f.split("/")[0]
        assert classes.setdefault(l, breed) == breed, (l, breed)
    lines[split] = [f"{f},{l}" for f, l in zip(files, labels)]

assert sorted(classes) == list(range(120))
for split in ("train", "val"):
    with open(os.path.join(out_dir, f"{split}.txt"), "w") as fid:
        fid.write("\n".join(lines[split]) + "\n")
with open(os.path.join(out_dir, "all.txt"), "w") as fid:
    fid.write("\n".join(lines["train"] + lines["val"]) + "\n")
with open(os.path.join(out_dir, "classes.txt"), "w") as fid:
    fid.write("\n".join(classes[i].split("-", 1)[1] for i in range(120)) + "\n")
print({k: len(v) for k, v in lines.items()}, "classes", len(classes))
