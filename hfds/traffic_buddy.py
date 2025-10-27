
import os
import json
import datasets

_CITATION = """\
Dataset: Traffic Buddy
"""

_DESCRIPTION = """\
Traffic Buddy dataset for Vietnamese Video Question Answering about traffic laws.
Includes train and public_test splits.
"""

_HOMEPAGE = "https://example.com"  # optional
_LICENSE = "CC BY-NC 4.0"

# ========================
# Dataset Builder
# ========================

class TrafficBuddy(datasets.GeneratorBasedBuilder):
    """Traffic Buddy Video QA Dataset."""

    VERSION = datasets.Version("1.0.0")

    BUILDER_CONFIGS = [
        datasets.BuilderConfig(
            name="default",
            version=VERSION,
            description="Traffic Buddy dataset with train and public_test splits.",
        )
    ]

    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        features = datasets.Features(
            {
                "id": datasets.Value("string"),
                "question": datasets.Value("string"),
                "choices": datasets.Sequence(datasets.Value("string")),
                "answer": datasets.Value("string"),
                "support_frames": datasets.Sequence(datasets.Value("float32")),
                "video_path": datasets.Value("string"),
            }
        )
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=features,
            homepage=_HOMEPAGE,
            license=_LICENSE,
            citation=_CITATION,
        )

    def _split_generators(self, dl_manager: datasets.DownloadManager):
        # ⚠️ Không tải từ internet, chỉ load local
        base_dir = os.path.join(self.config.data_dir)  # path user cung cấp
        train_path = os.path.join(base_dir, "train/train.json")
        public_path = os.path.join(base_dir, "public_test/public_test.json")

        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={
                    "json_path": train_path,
                    "base_dir": base_dir,
                },
            ),
            datasets.SplitGenerator(
                name="public_test",  # custom split
                gen_kwargs={
                    "json_path": public_path,
                    "base_dir": base_dir,
                },
            ),
        ]

    def _generate_examples(self, json_path, base_dir):
        """Yields examples."""
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)["data"]

        for idx, item in enumerate(data):
            yield idx, {
                "id": item["id"],
                "question": item["question"],
                "choices": item.get("choices", []),
                "answer": item.get("answer", None),
                "support_frames": item.get("support_frames", []),
                "video_path": os.path.join(base_dir, item["video_path"]),
            }
