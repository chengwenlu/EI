"""Reproducible model/weight identities; importable without PyTorch."""

from copy import deepcopy


KINETICS_NORMALIZATION = {"mean": [0.43216, 0.394666, 0.37645], "std": [0.22803, 0.22145, 0.216989]}
IMAGENET_NORMALIZATION = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
MVIT_NORMALIZATION = {"mean": [0.45, 0.45, 0.45], "std": [0.225, 0.225, 0.225]}
BACKBONE_SPECS = {
    "r3d18": {
        "name": "R3D-18", "family": "3D CNN", "weights_id": "R3D_18_Weights.KINETICS400_V1",
        "url": "https://download.pytorch.org/models/r3d_18-b3b3357e.pth",
        "normalization": KINETICS_NORMALIZATION,
    },
    "r2plus1d18": {
        "name": "R(2+1)D-18", "family": "factorized 3D CNN", "weights_id": "R2Plus1D_18_Weights.KINETICS400_V1",
        "url": "https://download.pytorch.org/models/r2plus1d_18-91a641e6.pth",
        "normalization": KINETICS_NORMALIZATION,
    },
    "mc3_18": {
        "name": "MC3-18", "family": "mixed 2D/3D CNN", "weights_id": "MC3_18_Weights.KINETICS400_V1",
        "url": "https://download.pytorch.org/models/mc3_18-a90a0ba3.pth",
        "normalization": KINETICS_NORMALIZATION,
    },
    "tsm_resnet50": {
        "name": "TSM-ResNet50", "family": "2D CNN with temporal shift",
        "weights_id": "official TSM Kinetics-400 RGB ResNet50 shift8 blockres uniform16 e50",
        "url": "https://hanlab18.mit.edu/projects/tsm/models/TSM_kinetics_RGB_resnet50_shift8_blockres_avg_segment16_e50.pth",
        "sha256": "fb1f718819b94efc2dd71125e76b7ce64c529bc15eafbe81fc091ab1faef16c7",
        "normalization": IMAGENET_NORMALIZATION,
    },
    "swin3d_t": {
        "name": "Video Swin-T", "family": "window video transformer", "weights_id": "Swin3D_T_Weights.KINETICS400_V1",
        "url": "https://download.pytorch.org/models/swin3d_t-7615ae03.pth",
        "normalization": IMAGENET_NORMALIZATION,
    },
    "mvit_v2_s": {
        "name": "MViTv2-S", "family": "multiscale video transformer", "weights_id": "MViT_V2_S_Weights.KINETICS400_V1",
        "url": "https://download.pytorch.org/models/mvit_v2_s-ae3be167.pth",
        "normalization": MVIT_NORMALIZATION,
    },
}
BACKBONES = tuple(BACKBONE_SPECS)
OFFICIAL_FINGERPRINTS = {
    "whbus": "ddb54013b786468a983f885db77dc402981e808f90403e6e0b084ba528885c62",
    "miccai-buv": "3dffeebf9a6269cead7d319f45a2cd3ddc3ad59c9599b173eaf1d0376a6e5fdc",
}


def backbone_spec(name):
    if name not in BACKBONE_SPECS:
        raise ValueError(f"Unknown backbone: {name}")
    return deepcopy(BACKBONE_SPECS[name])
