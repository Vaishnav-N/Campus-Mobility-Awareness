# Real-Time Campus Mobility Awareness

**Live detection, license plate reading and grounded scene descriptions, all on one laptop.**

Course project for ECGR-6119/8119 Applied Artificial Intelligence (Dr. Minhaj Nur Alam), UNC Charlotte, Fall 2026. Author: Vaishnav Nimmagadda.

![Live view with the scene description panel](docs/live_traffic.jpg)

One camera and one laptop GPU watch a road scene and, live:

1. **Aim 1 – vehicles and plates.** Cars, buses and trucks are detected and tracked, their license plates are found and read, the readings are combined across frames, and every vehicle is logged with its number, plate, confidence and a one-line summary.
2. **Aim 2 – other road users.** People, bicycles, motorcycles, buses, trucks and e-scooters are detected. E-scooters use a detector trained in this project.
3. **Aim 3 – scene descriptions.** Every two seconds the system writes a short description that uses only what it detected (scene type, counts, plates). Three writers are compared: a template, a pretrained vision-language model (Qwen2-VL-2B), and a 1.9-million-parameter language model trained from scratch in this project.

The full write-up is in [`docs/final_report.pdf`](docs/final_report.pdf).

## Results at a glance

| What | Result |
|---|---|
| Plate detector (1,020 test images) | mAP@0.5 **0.971**, mAP@0.5:0.95 0.698 |
| Plates read exactly, 222 US plates (OpenALPR) | plate-specific reader on crop **86.5%**; EasyOCR 9.9–13.1% |
| Damaged plates: one view vs vote over five | 50.9% → **69.4%** exact |
| Live speed, 60-s motorway clip | **29.1 FPS** processing, 22.2 FPS end to end (target 20) |
| Live plate reading | 31 of 53 vehicles with a visible plate (58.5%) |
| Speed cost of extra road-user classes | under 2% |
| E-scooter detector (v3), mAP@0.5 | US riders **0.938**, parked 0.796, Korean riders 0.995 |
| Pretrained detector on COCO val2017, mAP@0.5 (input 960) | person 0.827, bus 0.840, motorcycle 0.771, car 0.719, bicycle 0.615, truck 0.598 |
| Scene descriptions, manual rating of 50 scenes against the pictures (correct / fluency 1–5) | template 49/50, 3.00; Qwen2-VL-2B 36/50, 4.00; small model 33/50, 3.74 |
| Scene descriptions, automatic check on 70 scenes (nothing made up / nothing left out) | template 100% / 100%; Qwen 61.4% / 60.0%; small model 92.9% / 98.6% |

All result tables are in [`results/`](results/).

## Repository layout

```
scripts/            all code (see the table below)
notebooks/replicate.ipynb   runs the whole project in order and shows the result tables
results/            result tables (CSV) and figures from our runs
weights/            trained plate detector, e-scooter detector and small language model
docs/               final report and screenshots
datasets/facts2text/pairs_v3.jsonl   the 10,000 teacher sentences used to train the small model
setup.ps1, requirements.txt, requirements-lock.txt   environment setup (the lock file has the exact versions used)
```

| Script | What it does |
|---|---|
| `check_gpu.py` | checks Python, PyTorch and the GPU |
| `download_plates.py` | downloads the Roboflow plate dataset |
| `train_plates.py` | fine-tunes YOLO11s as a plate detector and scores it on the test split |
| `eval_ocr.py` | EasyOCR vs fast-plate-ocr on the OpenALPR US set (optional argument: detector input size) |
| `eval_robustness.py` | plate reading under blur, low resolution, low light and glare; one view vs voting |
| `download_scooters.py`, `download_scooters_parked.py`, `download_roboflow.py` | download the e-scooter datasets |
| `prepare_escooter_data.py` | converts and combines the e-scooter datasets |
| `train_scooters.py` | trains the e-scooter detector and scores it per test source |
| `eval_coco_road_users.py` | per-class scores of the pretrained detector on COCO val2017 |
| `live.py` | the live system (video file, webcam or phone camera) |
| `scene.py`, `describe.py`, `panel.py` | scene classifier, template sentences, side panel |
| `make_facts2text_data.py` | Qwen writes teacher sentences for random fact sets |
| `train_facts2text.py`, `facts2text.py` | trains and runs the small language model |
| `describe_vlm.py` | Qwen descriptions, automatic fact check, rating sheet |
| `list_cameras.py` | lists cameras and their picture size |
| `install_weights.py` | copies the released weights to where the scripts expect them |

## Setup

Tested on Windows 11, NVIDIA RTX 5060 Laptop GPU (8 GB), Python 3.12, PyTorch 2.11 with CUDA 12.8.

```powershell
git clone <this repository>
cd <repository folder>
powershell -ExecutionPolicy Bypass -File setup.ps1
```

`setup.ps1` creates `.venv`, installs PyTorch with CUDA and the packages in `requirements.txt`, and runs `scripts\check_gpu.py`. On Linux, create a virtual environment, install PyTorch for your CUDA version from pytorch.org, then `pip install -r requirements.txt`.

To use our trained models without retraining:

```powershell
.\.venv\Scripts\python scripts\install_weights.py
```

## Data

Datasets are not stored in this repository. Put each one under `datasets/` as shown.

| Dataset | Where to get it | Folder | License |
|---|---|---|---|
| License Plate Recognition v11 | `scripts/download_plates.py` (needs a free Roboflow API key in `roboflow_key.txt` or `ROBOFLOW_API_KEY`) | `datasets/plates` | CC BY 4.0 |
| OpenALPR benchmark, US images | `endtoend/us` from [github.com/openalpr/benchmarks](https://github.com/openalpr/benchmarks) | `datasets/openalpr_us` | see source |
| ScooterDet | [zenodo.org/records/10578641](https://zenodo.org/records/10578641), unzip so it has `images/` and `labels/` | `datasets/scooterdet` | see source |
| E-Scooter, Human, Helmet | `scripts/download_scooters.py` | `datasets/escooter_roboflow` | Public Domain |
| electric_scooter (ETG) | `scripts/download_scooters_parked.py` | `datasets/escooter_parked_roboflow` | CC BY 4.0 |
| electric scooters images v10 | `scripts/download_roboflow.py yolov7-ow4kh electric-scooters-images escooter_extra1` | `datasets/escooter_extra1` | CC BY 4.0 |
| COCO val2017 | downloaded by `scripts/eval_coco_road_users.py` | `datasets/coco_val` | see source |

Live tests used free stock video clips, which are not redistributed here. Put any video in `videos/`.

## Replicating the results

Run [`notebooks/replicate.ipynb`](notebooks/replicate.ipynb) from top to bottom, or run the same commands in PowerShell from the repository folder:

```powershell
# Aim 1
.\.venv\Scripts\python scripts\download_plates.py
.\.venv\Scripts\python scripts\train_plates.py
.\.venv\Scripts\python scripts\eval_ocr.py
.\.venv\Scripts\python scripts\eval_ocr.py 1280
.\.venv\Scripts\python scripts\eval_robustness.py
.\.venv\Scripts\python scripts\live.py --source videos\traffic1.mp4 --name speed_vehicles --no-show

# Aim 2
.\.venv\Scripts\python scripts\download_scooters.py
.\.venv\Scripts\python scripts\download_scooters_parked.py
.\.venv\Scripts\python scripts\download_roboflow.py yolov7-ow4kh electric-scooters-images escooter_extra1
.\.venv\Scripts\python scripts\prepare_escooter_data.py
.\.venv\Scripts\python scripts\train_scooters.py
.\.venv\Scripts\python scripts\eval_coco_road_users.py
.\.venv\Scripts\python scripts\live.py --source videos\traffic1.mp4 --name speed_road_users --road-users --no-show

# Aim 3 (one run per clip with --describe, then the comparison)
.\.venv\Scripts\python scripts\live.py --source videos\traffic1.mp4 --name d_traffic1 --road-users --scooters --describe --imgsz 960 --no-show
.\.venv\Scripts\python scripts\make_facts2text_data.py     # optional: the output is already in datasets/facts2text
.\.venv\Scripts\python scripts\train_facts2text.py
.\.venv\Scripts\python scripts\describe_vlm.py d_traffic1 d_street1 d_street2 d_scooter4 d_traffic2 d_scooter2 d_scooter5
```

The notebook's command cells are the same steps that were run as scripts during the project (training and testing take several hours on the laptop). Its results section reads the saved files in `results/` and is stored with its outputs.

Our seven description runs used the clips `traffic1`, `traffic2`, `street1`, `street2`, `scooter2`, `scooter4` and `scooter5`. The manual rating of 50 scenes is in `results/aim3_descriptions/rating_sheet.csv` (summary in `rating_summary.csv`).

## Key settings

| Part | Settings |
|---|---|
| Frames | longer side shrunk to at most 1,920 px |
| Road-user detector | YOLO11s (COCO), confidence 0.3, input 640 (960 for street and scooter clips); ByteTrack |
| Plate detector | YOLO11s fine-tuned at 640 px, 50 epochs, batch 16; runs at 320 px, confidence 0.4, on vehicle crops |
| Plate search | every 2nd frame, the 8 largest vehicles at least 80 px wide; plates at least 40 px wide |
| Plate reader and vote | fast-plate-ocr `cct-s-v2-global-model`; best 25 reads kept per vehicle; accepted with at least 3 agreeing reads, average winning share at least 0.75, 5–8 characters; locked after 10 reads at 0.95 |
| E-scooter detector | YOLO11s, one class, 640 px, up to 40 epochs (early stop after 10), batch 16; live confidence 0.4 |
| Scene facts | every 60 frames; road users tracked at least 10 frames; plates with at least 6 characters and confidence 0.8; scene type shown when at least 50% sure |
| Qwen2-VL-2B-Instruct | fp16, greedy, at most 80 new tokens, no repeated 8-word runs |
| Small language model | character-level transformer, 4 layers, width 192, 4 heads, 1.89 M parameters; 5,074 training pairs; 80 epochs, batch 64, AdamW, one-cycle learning rate 1e-3; seed 0 |
| Rating sample | 50 of 70 scenes, drawn with seed 0 |

## Running live

```powershell
# a video file
.\.venv\Scripts\python scripts\live.py --source videos\traffic1.mp4 --name demo --describe --panel
# laptop webcam (camera 0), all road users
.\.venv\Scripts\python scripts\live.py --source 0 --name webcam --road-users --scooters --describe --panel
# phone as a wireless webcam (for example with Iriun Webcam); find its number with list_cameras.py
.\.venv\Scripts\python scripts\list_cameras.py
.\.venv\Scripts\python scripts\live.py --source 1 --name phone --road-users --scooters --describe --panel --imgsz 960
```

Main options: `--road-users` (people, bicycles, motorcycles), `--scooters` (e-scooter detector), `--describe` (scene descriptions), `--panel` (description panel beside the video), `--imgsz 960` (better for small objects), `--save` (writes `runs/<name>/annotated.mp4`), `--no-show`. Press `q` to stop. Each run writes `vehicle_log.csv`, `readings.csv`, `metrics.txt` and, with `--describe`, `descriptions.csv` to `runs/<name>/`.

## Limitations

- Live tests used stock video clips, not labeled campus footage; the motorway clip has UK plates while the reading test uses US plates.
- The live plate-reading rate (58.5%) counts valid reads; the clip has no true plate labels, so it is not an exact accuracy.
- The 50 scene descriptions were rated by one person (the author).
- Some test sets are small: 222 plates for reading, and few street-view parked scooters.

## References

- G. Jocher and J. Qiu, Ultralytics YOLO11, 2024. https://github.com/ultralytics/ultralytics
- Y. Zhang et al., "ByteTrack: Multi-object tracking by associating every detection box," ECCV 2022.
- R. Laroca et al., "A robust real-time automatic license plate recognition based on the YOLO detector," IJCNN 2018.
- S. M. Silva and C. R. Jung, "License plate detection and recognition in unconstrained scenarios," ECCV 2018.
- fast-plate-ocr: https://github.com/ankandrew/fast-plate-ocr
- EasyOCR: https://github.com/JaidedAI/EasyOCR
- B. Zhou et al., "Places: A 10 million image database for scene recognition," IEEE TPAMI 2018.
- P. Wang et al., "Qwen2-VL: Enhancing vision-language model's perception of the world at any resolution," arXiv:2409.12191, 2024. Model: https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct
- G. Hinton, O. Vinyals and J. Dean, "Distilling the knowledge in a neural network," arXiv:1503.02531, 2015.
- A. Vaswani et al., "Attention is all you need," NeurIPS 2017.
- D. Chen et al., "Performance evaluation of real-time object detection for electric scooters," arXiv:2405.03039, 2024 (ScooterDet).
- T.-Y. Lin et al., "Microsoft COCO: Common objects in context," ECCV 2014.
- OpenALPR benchmarks: https://github.com/openalpr/benchmarks
- Roboflow Universe datasets: see the Data table above.

Anthropic's Claude was used to help write and debug the code, analyse results and draft documents; see the Individual contribution section of the report.

## License

Code: MIT (see `LICENSE`). Released weights are trained on the datasets listed above and follow their licenses.
