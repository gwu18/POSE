IKORNPROJECT: 273 ORIGINAL IMAGES WITH POSTURE FOLDER LABELS

Only the newly uploaded sitting posture.v1i.yolov8.zip was used for images.
Its Roboflow export notice confirms 273 images and no image augmentations.
All 273 image files are included exactly once, with their bytes unchanged.
No images from the other dataset or augmented copies have been added.

CLASSES
good: All 97 source Good images are retained in good/ as requested. Three
additional images labeled Bad in the source were revised to good following
visual review because they show upright posture comparable to Good examples.
forward_head: Head/neck visibly forward or flexed relative to the shoulder,
with a comparatively upright torso.
slouched: Rounded/collapsed torso or hunched upper back. Slouched takes
precedence when forward head is also present.
uncertain: Obstructed landmarks, turned camera view, or reclined posture that
does not fit the three other categories confidently.
The folder assignments are provisional visual labels, not expert-validated
clinical or ergonomic ground truth. Some borderline poses remain subjective.
No temporal/transient state is inferred from these still images.

ORIENTATION
Some original images are sideways (640x480 without EXIF orientation tags).
They were viewed upright for review, but the output preserves the originals.
labels.csv records a recommended_clockwise_rotation_degrees value (90 or 0).
Normalize orientation before model training; do not rely on these files
containing orientation metadata. This rotation was NOT applied to the files.

FILES
Four top-level folders contain image-classification data.
labels.csv records the assigned class, source Good/Bad label, reason,
original split, orientation recommendation, and SHA-256 checksum per image.
summary.json gives counts.
source_notices/ contains attribution/export information copied from the ZIP.
These folder labels are new classification labels. No replacement YOLO pose
annotations are provided; the uploaded ZIP retains the original keypoints.

SPLITTING
The class folders are not train/validation/test splits. Several images show
the same people in the same recording setups. Split by person or session
before training to reduce leakage, and review uncertain/ before using it.

ATTRIBUTION / LICENSE
IKORNProject, sitting posture dataset (2024), CC BY 4.0:
https://universe.roboflow.com/ikornproject/sitting-posture-rofqf
https://creativecommons.org/licenses/by/4.0/
The uploaded fork preserves that license. This derivative reorganizes images
and adds the folder classifications described above; original images are
unchanged. The original source class IDs are 0 Bad, 1 Good.
