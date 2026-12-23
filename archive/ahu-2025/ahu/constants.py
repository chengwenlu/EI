"""Class indices from the official AHU RViT data loader."""

CLASSES = (
    "Tumor", "Cyst", "Inflammation", "Stone", "Nodule", "Injury",
    "Calcification", "Occupancy", "Hernia", "Vascular", "Polyp",
    "Ectopic", "Anomalies",
)
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}
SCHEMA_VERSION = 1

BACKBONES = (
    "resnet18", "efficientnet_b0", "densenet121", "resnet34", "convnext_tiny", "swin_t",
    "mobilenetv4_conv_medium", "mambaout_tiny",
)
TIMM_WEIGHTS = {
    "mobilenetv4_conv_medium": "mobilenetv4_conv_medium.e500_r256_in1k",
    "mambaout_tiny": "mambaout_tiny.in1k",
}
POOLING_MODES = ("mean", "attention", "redundancy_attention", "group_attention", "maxsoft")
