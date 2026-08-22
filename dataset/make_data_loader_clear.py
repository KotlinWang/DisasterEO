from dataset.make_data_loader_baseline import (
    MultimodalDamageAssessmentDataset as BaseMultimodalDamageAssessmentDataset,
)


class MultimodalDamageAssessmentDataset(BaseMultimodalDamageAssessmentDataset):
    def __init__(
        self,
        dataset_path,
        data_list,
        crop_size,
        type="train",
        data_loader=None,
        suffix=".tif",
        local_case=False,
        load_labels=True,
    ):
        kwargs = {}
        if data_loader is not None:
            kwargs["data_loader"] = data_loader
        super().__init__(
            dataset_path=dataset_path,
            data_list=data_list,
            crop_size=crop_size,
            type=type,
            suffix=suffix,
            local_case=local_case,
            load_labels=load_labels,
            dataset_dir="DisasterSet-Clear",
            **kwargs,
        )
