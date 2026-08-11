from .p2pnet import build
from .backbone_registry import list_backbones, print_backbone_info

# build the P2PNet model
# set training to 'True' during training
def build_model(args, training=False):
    return build(args, training)