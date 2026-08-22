import os

import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset


def img_loader(path):
    return np.array(Image.open(path), np.float32)


class MultimodalDamageAssessmentDataset(Dataset):
    def __init__(
        self,
        dataset_path,
        data_list,
        crop_size,
        type="train",
        data_loader=img_loader,
        suffix=".tif",
        local_case=False,
        load_labels=True,
        dataset_dir="DisasterSet",
    ):
        self.dataset_path = dataset_path
        self.data_list = data_list
        self.loader = data_loader
        self.data_pro_type = type
        self.suffix = suffix
        self.crop_size = crop_size
        self.local_case = local_case
        self.load_labels = load_labels
        self.dataset_dir = dataset_dir

    def _transform(self, augment, pre_img, post_opt_img, post_sar_img, label=None):
        operations = []
        if augment:
            operations.extend(
                [
                    A.RandomCrop(
                        width=self.crop_size,
                        height=self.crop_size,
                        p=1.0,
                    ),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                ]
            )
        operations.extend([A.Normalize(), ToTensorV2()])
        transform = A.Compose(
            operations,
            additional_targets={"image1": "image", "image2": "image"},
        )
        transform_args = {
            "image": pre_img,
            "image1": post_opt_img,
            "image2": post_sar_img,
        }
        if label is not None:
            transform_args["mask"] = label
        transformed = transform(**transform_args)

        images = (
            transformed["image"],
            transformed["image1"],
            transformed["image2"],
        )
        if label is None:
            return images
        return (*images, transformed["mask"])

    def __getitem__(self, index):
        sample_name = self.data_list[index]
        pre_img, post_opt_img, post_sar_img = self._load_images(sample_name)
        augment = "train" in self.data_pro_type

        if not self.load_labels:
            pre_img, post_opt_img, post_sar_img = self._transform(
                augment,
                pre_img,
                post_opt_img,
                post_sar_img,
            )
            return pre_img, post_opt_img, post_sar_img, sample_name

        clf_label = self.loader(self._label_path(sample_name))
        pre_img, post_opt_img, post_sar_img, clf_label = self._transform(
            augment,
            pre_img,
            post_opt_img,
            post_sar_img,
            clf_label,
        )
        loc_label = clf_label.clone()
        loc_label[(loc_label == 2) | (loc_label == 3)] = 1

        return (
            pre_img,
            post_opt_img,
            post_sar_img,
            loc_label,
            clf_label,
            sample_name,
        )

    def __len__(self):
        return len(self.data_list)

    def _data_root(self):
        dataset_dir = "LA_WildFire" if self.local_case else self.dataset_dir
        return os.path.join(self.dataset_path, dataset_dir)

    def _load_images(self, sample_name):
        data_root = self._data_root()
        pre_path = os.path.join(
            data_root,
            "pre-event",
            f"{sample_name}_pre_disaster{self.suffix}",
        )
        post_opt_path = os.path.join(
            data_root,
            "post-event-opt",
            f"{sample_name}_post_disaster_opt{self.suffix}",
        )
        post_sar_path = os.path.join(
            data_root,
            "post-event-sar",
            f"{sample_name}_post_disaster_sar{self.suffix}",
        )

        pre_img = self.loader(pre_path)[:, :, :3]
        post_opt_img = self.loader(post_opt_path)[:, :, :3]
        post_sar_img = self.loader(post_sar_path)
        post_sar_img = np.stack((post_sar_img,) * 3, axis=-1)
        return pre_img, post_opt_img, post_sar_img

    def _label_path(self, sample_name):
        return os.path.join(
            self._data_root(),
            "target",
            f"{sample_name}_building_damage{self.suffix}",
        )
