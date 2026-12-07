# PromptRL's rewards: GenEval, OCR and format

The rewards of PromptRL ([paper](https://arxiv.org/abs/2602.01382), [code](https://github.com/G-U-N/UniRL) at `53c28c9`), which trains a Qwen2.5-VL-3B prompt refiner and FLUX.1-dev together: each sample's reward is `format + generation reward`, both weighted 1.0, and the generation reward is the one its prompt's tag names. No paid API: GenEval and OCR are open models.

| Reward | Where | What |
|---|---|---|
| Format | `miles.rollout.rm_hub.promptrl.FormatScorer` (`format_reward`) | 1.0 when `<answer>.*?</answer>` appears anywhere in the refiner's output (across lines), else 0.0. `refined_prompt` is what FLUX renders: the last answer, stripped, or the whole output without tags. |
| GenEval | `miles.rollout.rm_hub.image.geneval.GenEvalScorer` → `geneval_server.py` | The release's partial credit (`scores`): per included object `1 - abs(count - found) / count`, plus color and position terms, averaged. Mask2Former Swin-S finds the objects and CLIP ViT-L-14 names their colors. |
| OCR | `miles.rollout.rm_hub.image.ocr.OCRScorer` | FlowGRPO's rule (`yifan123/flow_grpo@879042c`, `flow_grpo/ocr.py`), as `miles.rollout.rm_hub.ocr.OcrScorer` implements it for Flow-GRPO training, on PNG bytes: PaddleOCR in English without the angle classifier, on the CPU; the target is the original prompt's first double-quoted span; lowercased, spaces removed; 1 when the target appears in the reading, else `1 - min(edit distance, len) / len`. |

`miles.rollout.rm_hub.promptrl.rewards` gives each sample the release's reward, format plus generation: the `format` scorer reads the refiner's raw output, and `generation_rewards` scores each image with the scorer its sample's `metadata.reward_tag` names (`geneval` or `ocr`); GenEval reads the sample's `geneval_spec`, OCR its `original_prompt`, never the rewrite. The tag stays on the sample, so a run with several rewards can normalise advantages per tag, as the paper does.

## Files

| File | What it does |
|---|---|
| `make_data.py` | Converts FlowGRPO's GenEval train set (50,000), official GenEval (553), FlowGRPO's OCR train set (19,653) and OCR-1k (1,018) into Miles prompt data with the refiner's request and the tag, prompt and spec. |
| `reward_pools.yaml`, `scorers.yaml` | `--reward-pool-config` and `--scorer-config` for the three rewards. |
| `geneval_server.py`, `geneval_rules.py`, `geneval_object_names.txt` | GenEval over HTTP, in GenEval's own venv; the rules are numpy only. |
| `joint.py` | The joint step on `train_multi_policy.py`: the rollout that renders 2 original and 6 rewritten images per prompt, the shared advantages, each policy's converter, the step's dump and the generation-reward metrics. |
| `eval_release.py` | Scores the release's own renders: GenEval's layout and per-prompt results for the official evaluator, and OCR-1k with `OCRScorer`. Each refuses a render set that is not every prompt's images. |

## Training

`scripts/run_promptrl_qwen25_vl_3b_flux1_dev.py` trains the refiner and FLUX.1-dev together on 8 colocated GPUs at the paper's settings; `--flow-only` trains FLUX.1-dev alone on the same prompts and generation reward. Each step logs the generation reward alone as `rollout/reward/generation_mean` over its images (and `generation_refined_mean`, `generation_num_samples`), and the refiner's `rollout/reward/format_mean`; `rollout/reward/raw_*` is the total the advantages come from. `--dump-train-data` writes, per policy and rollout, what each sample trains on.

## Parity with the references

`tests/fast/rollout/rm_hub/promptrl/` checks our rewards against values the references' own code produced on the same inputs, recorded by its `make_fixtures.py`: 580 GenEval cases over all six tags (the release's service and GenEval's `evaluate_images.py`, their detector and CLIP replaced by recorded outputs), 600 OCR readings (FlowGRPO's `OcrScorer`, PaddleOCR replaced the same way) and the release's format and refined-prompt functions.

Kept as the release computes them, so training rewards match its:

- Partial credit goes below 0 when more than twice the asked count is found, a failed position check adds 0.0 and then 1.0 to the terms, and exclude clauses don't count.
- The detector and PaddleOCR get the PNG's RGB array, which they read as BGR, as the release and FlowGRPO feed them. GenEval's own evaluator reads files, as BGR, so its correctness can differ on an image; `correct` from the server applies GenEval's at-least rule to the same detections, and evaluations use GenEval's own `evaluate_images.py`.

Not copied from the release: its service's missing `common/utils.py`, its pinned port 18085 and GPUs 0-7, its exact-count strict check, its `tmp.jpg` writes and its pickle protocol (the server takes JSON).

## GenEval's venv

GenEval needs mmcv-full 1.7.2 and mmdet 2.27, which need torch 2.1, and Pillow below 11, whose `crop` refuses the NumPy box GenEval's `evaluate_images.py` passes it. On a Miles rx box (gcc 13, CUDA 13) mmcv's CUDA ops build only with gcc 12 and C++17, against a CUDA 12 toolkit:

```bash
uv venv /root/venv-geneval --python 3.10
export VIRTUAL_ENV=/root/venv-geneval PATH=/root/venv-geneval/bin:$CUDA12_HOME/bin:$PATH CUDA_HOME=$CUDA12_HOME
uv pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
uv pip install "numpy<2" "setuptools<70" wheel ninja packaging "opencv-python-headless<4.11" "pillow<11" pandas \
  open-clip-torch==2.26.1 clip-benchmark==1.6.1 mmdet==2.27.0 addict yapf==0.40.1 terminaltables pycocotools
git clone --depth 1 --branch v1.7.2 https://github.com/open-mmlab/mmcv.git && sed -i s/c++14/c++17/g mmcv/setup.py
(cd mmcv && CC=gcc-12 CXX=g++-12 MMCV_WITH_OPS=1 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=9.0 MMCV_CUDA_ARGS=-ccbin=g++-12 \
  uv pip install --no-build-isolation .)
mkdir -p /root/models && wget -O /root/models/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth \
  https://download.openmmlab.com/mmdetection/v2.0/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco_20220504_001756-743b7d99.pth
```

A CUDA 12 runfile installer repoints `/usr/local/cuda` even with `--toolkitpath`; restore it afterwards (`ln -sfn /etc/alternatives/cuda /usr/local/cuda`), or SGLang on the same box stops starting. Then start one server per GPU from the Miles checkout's root and list their URLs in `reward_pools.yaml`:

```bash
CUDA_VISIBLE_DEVICES=7 /root/venv-geneval/bin/python -m examples.experimental.promptrl.geneval_server --port 18300 \
  --detector-config /root/venv-geneval/lib/python3.10/site-packages/mmdet/.mim/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py \
  --detector-checkpoint /root/models/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth
```

## OCR's packages

The OCR pool's workers import PaddleOCR 2.x into Miles' own environment. Install it, remove the two OpenCV builds it pulls in (they share the `cv2` folder with the image's headless build, so remove them before putting that back), then put back the image's numpy and headless OpenCV:

```bash
pip install paddleocr==2.9.1 paddlepaddle==2.6.2 python-Levenshtein setuptools
pip uninstall -y opencv-python opencv-contrib-python
pip install --force-reinstall --no-deps "numpy==<image's>" "opencv-python-headless==<image's>"
```

On numpy 2 a bare `import paddleocr` fails (its imgaug reads `np.sctypes`); `OCRScorer` patches that before importing it. Checked on the Miles image (Python 3.12, numpy 2.3.5, opencv-python-headless 4.10.0.84): `OCRScorer` gives FlowGRPO's `OcrScorer` rewards on the same rendered text images. PaddleOCR downloads its English models on first use; fetch them once before a run, so the pool's workers don't race on a cold cache.

## Scoring the released checkpoints

The release's `unified_inference.py` renders each eval set with its defaults (40 steps, guidance 3.5, 1024², seed 42, batch size 8) and one greedy rewrite per prompt, shared by its images. It loads one copy of the model on each of `cuda:0` to `cuda:7` whatever `--num_gpus` says (`NUM_DEVICE = 8`, line 50), and the checkpoints read FLUX.1-dev's gated configs, so it needs eight GPUs and a token with FLUX.1-dev's licence accepted. It logs a failed batch and carries on, and writes into an existing folder, so `eval_release.py` refuses a set with an image missing or older than the run (its `config.json`); give every run a new folder. From a folder holding the UniRL, geneval and Miles checkouts, with `gen.sh`'s commands:

```bash
RUN=$PWD/runs/$(date -u +%Y%m%dT%H%M%SZ) && mkdir -p $RUN
(cd UniRL && python unified_inference.py --mode geneval --model_path wangfuyun/PrompRL/promptrl_geneval --model_type flux \
  --metadata_file prompts/evaluation_metadata.jsonl --output_dir $RUN/render/geneval --use_cot --cot_template geneval --n_samples 4)
(cd UniRL && python unified_inference.py --mode t2i --model_path wangfuyun/PrompRL/promptrl_ocr --model_type flux \
  --prompt_file prompts/ocr_test.txt --output_dir $RUN/render/ocr --use_cot --cot_template ocr_clarity_v2)
```

Score them with our pieces, from the Miles checkout:

```bash
# GenEval: lay the release's folders out as GenEval's, run GenEval's own evaluator in GenEval's venv, then per prompt.
python -m examples.experimental.promptrl.eval_release geneval-layout $RUN/render/geneval ../UniRL/prompts/evaluation_metadata.jsonl $RUN/geneval/images
(cd ../geneval && /root/venv-geneval/bin/python evaluation/evaluate_images.py $RUN/geneval/images --outfile $RUN/geneval/results.jsonl \
  --model-path /root/models \
  --model-config /root/venv-geneval/lib/python3.10/site-packages/mmdet/.mim/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py \
  && /root/venv-geneval/bin/python evaluation/summary_scores.py $RUN/geneval/results.jsonl)
python -m examples.experimental.promptrl.eval_release geneval-per-prompt $RUN/geneval/results.jsonl ../UniRL/prompts/evaluation_metadata.jsonl \
  $RUN/geneval/per_prompt.jsonl
# OCR-1k: our OCR scorer on the release's renders, one row per prompt, on JPEGs as the release's eval.py sends them.
python -m examples.experimental.promptrl.eval_release ocr $RUN/render/ocr ../UniRL/prompts/ocr_test.txt $RUN/ocr/per_prompt.jsonl --workers 32 --jpeg
```

Training scores the PNG; `--jpeg` is for comparing with the paper's number.
