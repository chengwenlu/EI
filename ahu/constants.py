"""Class indices from the official AHU RViT data loader."""

CLASSES = (
    "Tumor", "Cyst", "Inflammation", "Stone", "Nodule", "Injury",
    "Calcification", "Occupancy", "Hernia", "Vascular", "Polyp",
    "Ectopic", "Anomalies",
)
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}
SCHEMA_VERSION = 1
