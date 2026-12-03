# Methods and implementation notes

This is a factual reference for writing the report. Numerical results and reusable figures are in [RESULTS.md](RESULTS.md). Source paths below are relative to the Kinesis repository; the shareable evidence folder contains the run records needed without access to private images.

## Problem, classes and collection

Kinesis classifies a complete webcam frame into one of seven classes and uses six of them as explicit VLC commands. `idle` is a neutral state used to rearm the controller. The application performs image classification, not hand detection, localization, person identification, or recognition of a trajectory across time. The confirmation controller checks repeated static predictions.

| ID | Class | Custom pose | Public HaGRID labels | Effect |
| --- | --- | --- | --- | --- |
| 0 | idle | Hands lowered / neutral | Unsupported public gestures | Rearm only |
| 1 | play | Thumbs up | `like` | Play / resume |
| 2 | pause | Open palm | `stop`, `palm` | Pause |
| 3 | next | Two raised fingers / peace | `peace`, `peace_inverted` | Next track |
| 4 | previous | One raised index finger | `one` | Previous track |
| 5 | mute | Finger to lips | `mute` | Save volume and set it to zero |
| 6 | unmute | OK sign | `ok` | Restore the volume saved by Kinesis |

The local public source is the HaGRID `hagrid-sample-30k-384p` subset. The retained subset has **31,832 images**, with **7,972 distinct recorded participant IDs**. These are counts in the project’s subset, not the full HaGRID dataset. One conflicting annotation was excluded. Public idle comprises unsupported gestures and therefore differs from the neutral custom idle examples. A second hand labeled `no_gesture` in an otherwise valid command image does not make the whole image idle. Public bounding boxes are not used by the classifier.

The author and another person contributed the custom captures, taking turns with shared ID `P001`. Per-image identities were not recorded. There are four capture-session folders, dated November 25, 27, 28 and 29, 2026. The author manually removed blurred and mistakenly captured frames. The final dataset retains **1,625 images**; preparation records **456 curated removals** from the capture manifests. The earlier v3 dataset retained 744 images; v4 adds 881. All retained custom images are 640×480 pixels, as recorded in the manifest. The later collection intentionally included clearer, closer-to-camera hands according to the author; hand distance is not measured in metadata.

The capture tool (`src/data/capture_webcam.py`) supports manual capture and periodic capture, records a class/session/image manifest and saves JPEG images. Data are kept outside version control because images include faces. The local image copies and SHA256 checksums support reproducibility without publishing the photographs. Do not infer participants’ demographics, per-person counts or consent documentation from the images.

## Frozen splits and balancing

Diagram: [`diagrams/data-pipeline.png`](diagrams/data-pipeline.png).

| Final v4 source | Training | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| HaGRID | 22,328 | 4,717 | 4,787 | 31,832 |
| Custom | 1,139 | 248 | 238 | 1,625 |
| Combined | 23,467 | 4,965 | 5,025 | 33,457 |

Public images are split by participant using a deterministic SHA256 hash with seed 42 and target proportions 70%/15%/15%. All retained images for a public participant stay in one split; the resulting participant counts are 5,555/1,222/1,195. This prevents a public participant’s appearance and recording context from being shared across splits. It measures transfer to held-out public participants, even though the target label is the gesture.

Custom images use class/session-stratified **capture groups**, with target proportions 70%/15%/15%, rather than a random split of individual neighboring frames. Exact decoded RGB duplicates are grouped. Nearby captures within three seconds can also be grouped if their 256-bit difference-hash distance is at most six, mean RGB thumbnail difference at most four and 95th-percentile difference at most sixteen (128×96 thumbnail). The final grouping records 1,525 groups and 100 similar-nearby edges. Groups do not cross final splits. Sessions do cross splits; actual people cannot be separated because individual identities were not recorded.

v4 preserves all v3 assignments and assigns only the added capture groups. The added images contribute 618 training, 132 validation and 131 test images. The earlier custom test cohort remains 107 images. This enables a matched comparison of the old and new models on both cohorts. The final manifest SHA256 is `15c32eeb0329e7e33b00bbdcc9b2d8955c475501289a691ce85d4c82ab7dccc4`.

The final seven custom class totals are 229 idle, 205 play, 202 pause, 227 next, 263 previous, 265 mute and 234 unmute. All curated examples are retained; there is no minimum-class downsampling. Weighted sampling balances class probability during training. In the adapted model, each class receives equal total probability, with 80% of that class’s probability assigned to public training images and 20% to custom training images. Sampling is with replacement, so these are expected proportions, not exact batch quotas.

Every training epoch samples 22,328 images. An epoch therefore does not mean visiting every retained adapted-training image exactly once. The public-only baseline uses the same class-balanced sampling budget but no custom training images. Both baseline and adapted experiments use custom validation when selecting their checkpoint.

Relevant implementation: `src/data/prepare_mixed_dataset.py`, `src/data/extend_dataset.py`, `src/data/dataset.py`. Frozen metadata and all split-file hashes are in `evidence/dataset-v4-metadata.json`; aggregate counts are in `tables/`.

## ResNet transfer learning

Diagrams: [`diagrams/resnet18-transfer.png`](diagrams/resnet18-transfer.png) and [`diagrams/training-procedure.png`](diagrams/training-procedure.png).

The development sequence was:

| Stage | Change / lesson | Full Nibi runs |
| --- | --- | --- |
| Initial runs | Established transfer, Slurm training and checkpoint retrieval; tiny pilots only verified the pipeline | Baseline 28993804; adapted 29019962 |
| dataset-v2 | Corrected `previous` from public `dislike` to `one` after the author clarified the recorded pose; session-separated custom evaluation remained weak | Baseline 29022687; adapted 29025036 |
| dataset-v3 | Retained curated custom images, used capture-group/class/session splitting, and compared public-only training with custom-adapted training | Baseline 29033502; adapted 29037237 |
| Live integration | Added temporal confirmation and VLC control; the author reported successful end-to-end operation | No new training needed |
| dataset-v4 | Added 881 clearer custom captures while preserving earlier splits; retrained from ImageNet and compared on matched cohorts | Adapted 29061396 |
| YOLO bonus | Same final v4 data and controlled training recipe, with a pretrained YOLO26n classification backbone | 29386634; 20 epochs, selected epoch 16 |

Earlier v1/v2 scores are not directly comparable to the final results because the label mapping and custom partition changed. Use v3/v4 for the main quantitative narrative. Dataset splitting was revised to match the project’s familiar-user demonstration objective; that revision does not establish performance on unseen custom people or recording sessions.

The primary model is torchvision ResNet18 initialized with `ResNet18_Weights.IMAGENET1K_V1`. ResNet18 is a practical choice for this project because it provides a compact residual-network baseline with reusable pretrained visual features and manageable local inference cost. It was not selected through a search over all ResNet variants.

The original final linear layer has 512 input features and 1,000 ImageNet outputs. It is replaced with `Linear(512, 7)`, initialized for the gesture labels. **All layers are fine-tuned**; the backbone is not frozen. The seven-class model has **11,180,103 trainable parameters**, about 44.72 MB of float32 parameter tensors (42.65 MiB), excluding buffers and framework overhead. Saved training checkpoints are larger because they also contain optimizer and other training state.

Every input is converted to RGB, corrected for EXIF orientation when loading a file, resized with preserved aspect ratio and padded to 224×224. Bilinear interpolation and RGB padding `(124,116,104)` are used. The full frame is retained to avoid cutting off fingertips or the hand-to-face relationship needed by mute. This choice also allows background/person context to influence predictions, which is a limitation.

Training-only augmentation consists of horizontal flipping with probability 0.5 and brightness/contrast jitter with magnitude 0.15. There is no random crop, rotation, bounding-box crop, or synthetic image generation. ResNet tensors are scaled to [0,1] and normalized with mean `(0.485,0.456,0.406)` and standard deviation `(0.229,0.224,0.225)`. Validation, testing and live inference use the same letterboxing and normalization without augmentation.

| Setting | Value |
| --- | --- |
| Initialization | Fresh ImageNet weights for each full run |
| Training scope | All model parameters |
| Loss | Multiclass cross-entropy, no label smoothing |
| Optimizer | AdamW, learning rate 0.0001, weight decay 0.0001 |
| Batch size | 32 |
| Maximum epochs | 20 |
| Early stopping | 5 epochs without improved selection score |
| Checkpoint criterion | Mean of public/custom validation macro F1 |
| Sampling | Equal class mass, replacement; adapted custom fraction 0.2 |
| Samples per epoch | 22,328 |
| Seed | 42 |
| Learning-rate scheduler | None |
| Data-loader workers / CPU threads | 0 / 2 |
| GPU training | Automatic mixed precision with gradient scaling |
| Validation and final test inference | Float32 |

The final adapted v4 ResNet checkpoint is epoch 16, selected from a 20-epoch run. It was trained on Nibi job **29061396**, using an NVIDIA H100 80GB HBM3 **MIG 1g.10gb allocation**, not an exclusive full H100. Slurm requested four CPUs, 16 GiB RAM and two hours. The run completed in 49 minutes 18 seconds including job startup; the measured training loop took 2,930.66 seconds. The recorded training environment is Python 3.11.5, PyTorch 2.14.1, torchvision 0.29.2 and CUDA 13.2. Preserve the recorded versions even if current library versions differ.

All application writes on Nibi remain beneath `/scratch/aeon/kinesis`. The user transfers source/weights with rsync, submits Slurm jobs manually and downloads selected checkpoints and logs. `config.json` records dataset and source-code hashes; `history.jsonl` records each epoch; `summary.json` records selection, duration and peak allocated GPU memory.

## Controlled YOLO comparison

Diagram: [`diagrams/yolo-comparison-design.png`](diagrams/yolo-comparison-design.png) shows the shared recipe, the two networks and the measured trade-off.

The bonus experiment uses **YOLO26n-cls**, the classification variant, with official ImageNet pretrained weights and a new seven-class output head. Ultralytics is pinned to **8.4.226**. The official pretrained asset is SHA256-verified before loading. The seven-class model has **1,540,071 trainable parameters**. The classifier consumes the same full frames and predicts the same labels; it does not detect boxes.

The comparison deliberately reuses the Kinesis PyTorch training loop, frozen v4 partitions, augmentation geometry, sampler, batch size, optimization settings, seed, epoch budget and checkpoint criterion. It **does not use the default Ultralytics training recipe**. YOLO uses RGB float tensors in [0,1] without ResNet’s ImageNet mean/std normalization, matching the classification model’s expected input convention. Both models are fully fine-tuned from their own ImageNet pretrained weights; they do not share an identical pretraining history.

The wrapper preserves raw logits for cross-entropy and uses softmax only for reported probabilities. The 1,000-class pretrained output layer is replaced with seven outputs; matching backbone tensors are transferred. The saved checkpoint stores the model configuration, class order and preprocessing contract to make reloads explicit.

Nibi ran a tiny GPU smoke check first, then trained a fresh full model and evaluated its selected checkpoint on the held-out v4 test files. The smoke results are diagnostic and excluded from the report. Full run **29386634** completed 20 epochs, selected epoch **16**, and recorded **3,060.86 seconds (51.01 minutes)** for its training loop. Its best source-balanced validation macro F1 was **84.70%**. The run used the same recorded Python, PyTorch, torchvision, CUDA and H100 MIG allocation type as the final ResNet run. These are separate allocations, not a controlled simultaneous GPU speed benchmark.

The Nibi YOLO environment uses the module-provided OpenCV 4.14.0 and a separate virtual environment reusing the existing CUDA-enabled Torch installation. `evidence/yolo-environment.lock.txt` and `evidence/yolo-modules.txt` record the actual dependency and module versions. Ultralytics 8.4.226 and Polars 2.2.0 are recorded in that environment. The default desktop ResNet/VLC environment remains separate from the YOLO dependency environment.

Interpret the result as a comparison of two selected configurations under a shared recipe and constrained budget. Identical optimizer settings help control the experiment but need not be optimal for both architectures. One run is insufficient to establish a statistically reliable model-family ranking. Report measured accuracy, F1, parameter count and runtime tradeoffs together.

## Evaluation definitions and protocol

For each class, let TP be correctly predicted positives, FP predictions of that class for other true classes, and FN missed instances of the class:

- Accuracy = total correct predictions / total images.
- Precision = TP / (TP + FP).
- Recall = TP / (TP + FN).
- F1 = 2 × precision × recall / (precision + recall).
- Macro precision, recall and F1 are the arithmetic mean of the seven per-class scores. Undefined denominators are assigned zero. Macro recall is the balanced accuracy reported by the evaluator.

Macro F1 makes poor minority-class recognition visible despite the large public idle class. Precision matters because wrong commands are disruptive; recall matters because missed intended gestures reduce responsiveness. Per-class support and confusion matrices identify specific confusions rather than hiding them in one number.

The checkpoint is selected on validation **before** final test evaluation. The selection score gives public and custom validation equal weight. Pooled test metrics are calculated from the summed confusion matrices, not by averaging the two sources’ F1 values. Predictions are unthresholded per-image argmax labels. No test-based threshold search or checkpoint selection is part of the final evaluation commands.

The v3 public-only/adapted comparison uses identical v3 tests. The v3/v4 adapted comparison evaluates both checkpoints on the same v4 public, earlier-custom and added-custom cohorts; the v3 model was not trained on the added images. Public results reused from a previous evaluation were accepted only after checkpoint, dataset, environment and provenance verification. The YOLO comparison uses the final adapted v4 ResNet and the same v4 test cohorts.

After downloading YOLO, its selected checkpoint was independently evaluated on all 5,025 test images locally using the same CPU Python/Torch/torchvision/Pillow versions recorded for ResNet. The report uses this local YOLO evaluation. Compared with the archived Nibi evaluation, eight HaGRID labels changed (four corrected and four regressed), while all 238 custom labels matched. Public accuracy stayed 79.26%, and public macro F1 changed from 76.45% to 76.51%. CPU/GPU execution and library versions differ, and the individual cause was not isolated. No checkpoint, split, threshold or training setting was changed after reviewing these results.

The handoff generator recomputes the saved aggregate metrics from each confusion matrix, checks checkpoint hashes and frozen split-file hashes, verifies class counts against the manifest and verifies that public participant IDs and custom capture groups do not overlap across final splits. This does not prove that all visually similar frames were found by the grouping heuristic.

## Live processing and command confirmation

Diagrams: [`diagrams/system-overview.png`](diagrams/system-overview.png) (components and threads) and [`diagrams/gesture-state-machine.png`](diagrams/gesture-state-machine.png) (confirmation states and transitions).

```mermaid
flowchart LR
  A[OpenCV webcam frame] --> B[BGR to RGB]
  B --> C[Full-frame letterbox 224 × 224]
  C --> D[Tensor and ImageNet normalization]
  D --> E[ResNet18 logits]
  E --> F[Softmax and top two classes]
  F --> G[Confidence and temporal confirmation]
  G --> H[Single pending command]
  H --> I[MPRIS over session D-Bus]
  I --> J[Local VLC playlist]
```

The inference image is unmirrored; only the preview display is mirrored. The application displays predicted class/confidence and controller status. Camera frames are not recorded by the live inference application.

Default action requirements are:

| Guard | Default behavior |
| --- | --- |
| Confidence | Top-class softmax score at least 0.80 |
| Margin | Top score exceeds runner-up by at least 0.20 |
| Gesture confirmation | At least 4 consecutive qualifying frames and at least 0.60 seconds |
| Rearming | Return to idle for at least 3 qualifying frames and 0.35 seconds |
| Cooldown | At least 1.50 seconds between actions |
| Stale-frame protection | A frame gap over 0.75 seconds resets confirmation/rearming |
| Held gesture | One command per confirmed hold; idle required before another |
| Manual control | Space suspends/resumes; Q/Esc exits |
| Player failure | Suspend controls and display the error |

The time and frame requirements both apply. Low-confidence/jittering predictions interrupt confirmation. These rules reduce isolated errors and repeated actions, but cannot fix a consistently wrong high-confidence prediction. Softmax confidence is a score, not a calibrated probability of correctness.

Commands target VLC’s MPRIS interface through `gdbus` on the local session bus. Play and pause are explicit commands rather than a toggle. The chosen player owner is pinned for the session. Mute stores VLC’s current volume and unmute restores it. One asynchronous dispatch worker permits one pending command rather than a backlog of stale actions. The app supports preview, dry-run and real-control modes.

Relevant code: `src/inference/webcam.py`, `src/control/gestures.py`, `src/control/session.py`, `src/control/media.py`. Tests cover temporal gating, cooldown/rearming, stale frames, player errors, input preprocessing, frozen data handling, model loading and YOLO logits/checkpoint behavior. A separate opt-in VLC integration test uses a private D-Bus session and silent audio; automated tests and the demonstration are not a quantified study of user command success.

## Runtime measurements and limitations

CPU benchmarking uses batch size one, float32, PyTorch eager execution without graph compilation or model fusion, and two Torch CPU threads. The measured CPU is an **Intel Core i7-1185G7 @ 3.00GHz**, with eight logical CPUs reported. The shared benchmark environment is Python 3.12.7, Torch 2.15.0+cpu and torchvision 0.29.2+cpu. Seven decoded custom validation images, one per class, are reused. Each of three rounds warms up for twenty iterations, then measures one hundred samples; the paired run alternates model order between rounds. Model-only timing excludes preprocessing. The second timing includes letterboxing, tensor conversion, model-specific normalization, forward pass, softmax and argmax.

Both timings exclude webcam acquisition, file decoding, drawing the display, D-Bus calls and VLC response. They are not end-to-end FPS or action latency. The deliberate 0.60-second hold, idle rearming and cooldown affect interaction speed independently of model inference. Laptop temperature and other activity can affect observed latency; report median and p95 alongside mean.

Important remaining limitations are the small custom test set; shared participant IDs; mixed recording sessions; remaining near-duplicate/context correlation; one random seed per experiment; and reuse of images across earlier exploratory dataset versions. Public held-out participants provide a stronger generalization check than the custom split. Full-frame classification can use background/face context, and public/custom idle differ semantically. The tests do not cover arbitrary new users, lighting, occlusion, multiple simultaneous people or commands, all camera distances, or long-duration false activation rates.

The next scientifically useful extension would be a new recording session kept entirely outside training and validation, with explicit participant IDs and a predeclared evaluation protocol. Additional models, threshold calibration or hand detection should be selected using validation data and then evaluated on a fresh holdout.
