from PIL import Image

from miles.rollout.rm_hub.image.hpsv3 import HPSv3Scorer


class _ScoresBySize(HPSv3Scorer):
    """HPSv3's typed call with its model replaced: an image scores its width, so the test sees which image it got."""

    def __init__(self) -> None:
        self.seen: list[tuple[tuple[int, int], str]] = []

    def score_images(self, images, prompts):
        self.seen += [(image.size, prompt) for image, prompt in zip(images, prompts, strict=True)]
        return [float(image.size[0]) for image in images]


def test_a_typed_call_scores_images_read_from_paths_and_a_bad_payload_fails_only_itself(tmp_path):
    Image.new("RGB", (32, 16)).save(tmp_path / "a.png")
    Image.new("RGB", (48, 16)).save(tmp_path / "b.png")
    (tmp_path / "broken.png").write_bytes(b"not an image")
    scorer = _ScoresBySize()

    results = scorer.call_batch(
        [
            {"image_path": str(tmp_path / "a.png"), "prompt": "a cat"},
            {"image_path": str(tmp_path / "missing.png"), "prompt": "a dog"},
            {"image_path": str(tmp_path / "broken.png"), "prompt": "a cow"},
            {"prompt": "no image"},
            {"image_path": str(tmp_path / "b.png"), "prompt": 7},
            {"image_path": str(tmp_path / "b.png"), "prompt": "a bird"},
        ]
    )

    assert results[0] == {"score": 32.0} and results[5] == {"score": 48.0}
    assert [result["score"] for result in results[1:5]] == [None] * 4
    assert "FileNotFoundError" in results[1]["error"] and "UnidentifiedImageError" in results[2]["error"]
    assert "KeyError" in results[3]["error"] and results[4]["error"] == "prompt is a int, not a string"
    assert scorer.seen == [((32, 16), "a cat"), ((48, 16), "a bird")]
