import torchvision.transforms as standard_transforms
from .SHHA import SHHA


# Shared normalization transform for ImageNet-pretrained backbones
_IMAGENET_TRANSFORM = standard_transforms.Compose([
    standard_transforms.ToTensor(),
    standard_transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]),
])


def loading_data(data_root,
                 train_list="shanghai_tech_part_a_train.list",
                 eval_list="shanghai_tech_part_a_test.list"):
    """
    Generic crowd dataset loader factory.

    Args:
        data_root: root path containing list files and image/GT data
        train_list: filename of the training list file (relative to data_root)
        eval_list: filename of the evaluation list file (relative to data_root)

    Returns:
        (train_set, val_set): torch Dataset objects
    """
    transform = _IMAGENET_TRANSFORM

    train_set = SHHA(data_root, train=True, transform=transform,
                     patch=True, flip=True,
                     train_list=train_list, eval_list=eval_list)

    val_set = SHHA(data_root, train=False, transform=transform,
                   train_list=train_list, eval_list=eval_list)

    return train_set, val_set
