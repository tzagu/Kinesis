# References and provenance

Use the citation style required by your course. These are primary sources for the methods; the project’s experimental results come from the local saved artifacts, not from published benchmark tables. Web documentation was checked on December 3, 2026. Pin the package/model versions in the report because current documentation can change.

1. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** Deep Residual Learning for Image Recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 770–778. [Original CVPR paper](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html). Cite when introducing residual networks.
2. **Kapitanov, A., Kvanchiani, K., Nagaev, A., Kraynov, R., & Makhliarchuk, A. (2024).** HaGRID — HAnd Gesture Recognition Image Dataset. *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision*, 4572–4581. [Original WACV paper](https://openaccess.thecvf.com/content/WACV2024/html/Kapitanov_HaGRID_--_HAnd_Gesture_Recognition_Image_Dataset_WACV_2024_paper.html). [Dataset authors’ repository](https://github.com/hukenovs/hagrid). Cite the original dataset; the project uses a local approximately 30k subset, not the complete current HaGRIDv2 release.
3. **PyTorch / torchvision contributors.** [ResNet18 model and pretrained weights documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html). Cite the implementation and `IMAGENET1K_V1` initialization. Kinesis replaces the output layer and uses full-frame letterboxing instead of the stock evaluation center crop.
4. **Ultralytics.** [Image classification documentation](https://docs.ultralytics.com/tasks/classify/) and [Ultralytics 8.4.226 package record](https://pypi.org/project/ultralytics/8.4.226/). Cite the **YOLO26n-cls** classification model and software version. Kinesis uses its own controlled training loop, not the default Ultralytics trainer. Do not substitute ImageNet benchmark accuracy from this page for measured gesture accuracy.
5. **Ultralytics model asset.** [Official pretrained YOLO26n classification weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-cls.pt). Downloaded asset size: 5,786,434 bytes. SHA256: `0dd6f8dbc448870ac98a3cbb7156f923f7ce21fed3755d4019169ffffd279e81`. This is the initial 1,000-class pretrained asset, not the trained seven-class checkpoint. The dependency carries Ultralytics licensing; preserve its attribution in distributed implementation material.
6. **OpenCV contributors.** [Getting Started with Videos](https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html). Cite the webcam acquisition/display library if needed.
7. **freedesktop.org.** [MPRIS Player interface specification](https://specifications.freedesktop.org/mpris-spec/latest/Player_Interface.html). Cite the interface used for explicit media control, playback navigation and volume.
8. **Course assignment.** *Assignment 3: Real-Time Image Classification with CNNs Using Transfer Learning (ResNet)*, Fall 2026, supplied course PDF. This is the source of the report rubric, YOLO bonus, video link, submission naming and AI acknowledgment requirements.

## Local evidence map

| Report claim | Evidence / implementation |
| --- | --- |
| Dataset sizes, label mapping, split ratios and exclusions | `evidence/dataset-v3-metadata.json`, `evidence/dataset-v4-metadata.json`, `tables/dataset-*.csv` |
| Two actual custom contributors, shared metadata ID | Author clarification on December 3, 2026; see correction below |
| Actual training configuration, software, device and source hashes | `evidence/<model>/config.json` |
| Per-epoch behavior and selected checkpoint | `evidence/<model>/history.jsonl`, `summary.json`, `tables/training-runs.csv` |
| v3 baseline versus custom-adapted test results | `evidence/resnet-v3-comparison.json` |
| v3/v4 results on matched test cohorts | `evidence/resnet-v4-comparison.json` |
| YOLO test results used in the report | `evidence/yolo-v4-cpu-evaluation.json` (same local environment as ResNet) |
| Original Nibi YOLO test results and comparison with local predictions | `evidence/yolo-v4-evaluation.json`, `evidence/yolo-cpu-verification.json` |
| Actual Nibi YOLO dependencies and modules | `evidence/yolo-environment.lock.txt`, `evidence/yolo-modules.txt` |
| Measured local latency | `evidence/cpu-benchmark.json`; read timing scope and environment |
| Temporal confirmation and VLC behavior | Repository `src/control/` and `src/inference/webcam.py` |
| Reproducible figure/table generation | Repository `experiments/build_report_handoff.py` |
| Integrity of copied evidence | `evidence/INDEX.csv` |

The original run records are preserved unchanged. Their one-participant prose reflects one shared recorded ID, not one actual person. Report **two people, shared P001, per-image identity unavailable, no person-disjoint custom split**. Do not edit old metadata to fix prose: its hashes define the frozen experiments. Apply the correction in the narrative.

New YOLO support extends the current source tree after the older ResNet runs. The training config’s source hashes describe the code used for that run; they need not match every current file. The original comparison records and their checkpoint hashes preserve the experiment provenance.

## AI assistance acknowledgment

The assignment permits generative AI with acknowledgment in the report and code comments. Review and adapt this wording to the actual group work:

> OpenAI Codex was used to assist with implementation, debugging, experiment scripting, evaluation checks, and preparation of report evidence and writing notes. The project author collected and curated the custom images, ran the cluster jobs, and tested the live application. The group reviewed the material used in the final submission. Reported experimental values were taken from saved training and evaluation artifacts rather than generated as estimates.

Only retain statements about group review after that review has taken place. Add any other AI tools or generated prose actually used by the report writer. Include the tool/provider and access date in your chosen citation style; do not invent a model version or a source URL for a private conversation. AI acknowledgment is separate from citing the research papers and software above.
