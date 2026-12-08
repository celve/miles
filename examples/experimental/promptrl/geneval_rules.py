"""GenEval's rules on one image's detections: which detections count, the official correctness and PromptRL's
partial-credit reward. Numpy only, so both `geneval_server.py` (GenEval's own venv) and Miles' tests import it.

Two rules share the detections:

- `official_correct` is GenEval's `evaluate` (djghosh13/geneval `evaluation/evaluate_images.py` 160-220): at least the
  asked count of each included object, with color and position checked on the most confident ones, and fewer than the
  count of each excluded one.
- `partial_score` is the training reward PromptRL trains on (G-U-N/UniRL@53c28c9,
  `rewards_services/api_services/geneval_scorer_service/gen_eval.py` 206-272, the `scores` its trainer reads), which is
  FlowGRPO's reward-server's: per included object, `1 - |count - found| / count`, and a color and a position term. It
  is kept as the release computes it, so it goes below 0 when more than twice the count is found, a failed position
  check adds 0.0 and then 1.0, and exclude clauses do not count.

`colors_of(classname, objects)` gives each object's color as GenEval's CLIP classifier names it; objects are a prefix of
`select_objects`' list for that class.
"""

from collections.abc import Callable, Sequence

import numpy as np

COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]
THRESHOLD = 0.3
COUNTING_THRESHOLD = 0.9
MAX_OBJECTS = 16
NMS_THRESHOLD = 1.0
POSITION_THRESHOLD = 0.1

DetectedObject = tuple[np.ndarray, np.ndarray | None]
Detections = dict[str, list[DetectedObject]]
ColorsOf = Callable[[str, list[DetectedObject]], list[str]]


def select_objects(
    bbox: Sequence[np.ndarray], segm: Sequence[Sequence[np.ndarray]] | None, classnames: list[str], tag: str
) -> Detections:
    """Each class's detections above the threshold (0.9 for counting prompts), most confident first, at most 16."""
    threshold = THRESHOLD if tag != "counting" else COUNTING_THRESHOLD
    detected = {}
    for index, classname in enumerate(classnames):
        ordering = np.argsort(bbox[index][:, 4])[::-1]
        ordering = ordering[bbox[index][ordering, 4] > threshold]
        ordering = ordering[:MAX_OBJECTS].tolist()
        objects = []
        while ordering:
            best = ordering.pop(0)
            objects.append((bbox[index][best], None if segm is None else segm[index][best]))
            ordering = [
                obj
                for obj in ordering
                if NMS_THRESHOLD == 1 or compute_iou(bbox[index][best], bbox[index][obj]) < NMS_THRESHOLD
            ]
        if objects:
            detected[classname] = objects
    return detected


def compute_iou(box_a, box_b) -> float:
    def area(box):
        return max(box[2] - box[0] + 1, 0) * max(box[3] - box[1] + 1, 0)

    i_area = area([max(box_a[0], box_b[0]), max(box_a[1], box_b[1]), min(box_a[2], box_b[2]), min(box_a[3], box_b[3])])
    u_area = area(box_a) + area(box_b) - i_area
    return i_area / u_area if u_area else 0


def relative_position(obj_a: DetectedObject, obj_b: DetectedObject) -> set[str]:
    """Where A is relative to B, factoring in both objects' sizes."""
    boxes = np.array([obj_a[0], obj_b[0]])[:, :4].reshape(2, 2, 2)
    center_a, center_b = boxes.mean(axis=-2)
    dim_a, dim_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
    offset = center_a - center_b
    revised_offset = np.maximum(np.abs(offset) - POSITION_THRESHOLD * (dim_a + dim_b), 0) * np.sign(offset)
    if np.all(np.abs(revised_offset) < 1e-3):
        return set()
    dx, dy = revised_offset / np.linalg.norm(offset)
    relations = set()
    if dx < -0.5:
        relations.add("left of")
    if dx > 0.5:
        relations.add("right of")
    if dy < -0.5:
        relations.add("above")
    if dy > 0.5:
        relations.add("below")
    return relations


def official_correct(objects: Detections, spec: dict, colors_of: ColorsOf) -> bool:
    correct = True
    matched_groups = []
    for req in spec.get("include", []):
        classname = req["class"]
        matched = True
        found = objects.get(classname, [])[: req["count"]]
        if len(found) < req["count"]:
            correct = matched = False
        else:
            if "color" in req and colors_of(classname, found).count(req["color"]) < req["count"]:
                correct = matched = False
            if "position" in req and matched:
                expected_rel, target_group = req["position"]
                if matched_groups[target_group] is None or not _all_related(
                    found, matched_groups[target_group], expected_rel
                ):
                    correct = matched = False
        matched_groups.append(found if matched else None)
    for req in spec.get("exclude", []):
        if len(objects.get(req["class"], [])) >= req["count"]:
            correct = False
    return correct


def partial_score(objects: Detections, spec: dict, colors_of: ColorsOf) -> float:
    rewards = []
    matched_groups = []
    for req in spec.get("include", []):
        classname = req["class"]
        count = req["count"]
        matched = True
        found = objects.get(classname, [])
        rewards.append(1 - abs(count - len(found)) / count)
        if len(found) != count:
            matched = False
            if "color" in req or "position" in req:
                rewards.append(0.0)
        else:
            if "color" in req:
                num_colored = colors_of(classname, found).count(req["color"])
                rewards.append(1 - abs(count - num_colored) / count)
                if num_colored != count:
                    matched = False
            if "position" in req and matched:
                expected_rel, target_group = req["position"]
                if matched_groups[target_group] is None:
                    matched = False
                    rewards.append(0.0)
                else:
                    if not _all_related(found, matched_groups[target_group], expected_rel):
                        matched = False
                        rewards.append(0.0)
                    # The release adds this whether or not the check failed.
                    rewards.append(1.0)
        matched_groups.append(found if matched else None)
    return sum(rewards) / len(rewards) if rewards else 0


def _all_related(found: list[DetectedObject], targets: list[DetectedObject], expected_rel: str) -> bool:
    return all(expected_rel in relative_position(obj, target) for obj in found for target in targets)
