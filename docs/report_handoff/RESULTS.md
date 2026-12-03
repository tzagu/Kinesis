# Verified results for the report

Generated from saved evidence; edit the final report, not this generated file.

**YOLO full training and test results included.**

Custom data contains two people taking turns under the shared P001 ID. Person identity was not recorded per image. Frozen historical JSON files say one participant because they count IDs; do not repeat that as a human count. Custom splits mix sessions and are not person-disjoint.

## Final model test metrics

| Model | Test cohort | N | Correct | Accuracy % | Macro P % | Macro R % | Macro F1 % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet18 adapted (v4) | hagrid-test | 4787 | 4175 | 87.22 | 84.15 | 86.32 | 85.14 |
| ResNet18 adapted (v4) | custom-test | 238 | 221 | 92.86 | 92.94 | 92.78 | 92.74 |
| ResNet18 adapted (v4) | combined-test | 5025 | 4396 | 87.48 | 84.97 | 86.90 | 85.85 |
| YOLO26n-cls adapted (v4) | hagrid-test | 4787 | 3794 | 79.26 | 76.17 | 77.11 | 76.51 |
| YOLO26n-cls adapted (v4) | custom-test | 238 | 217 | 91.18 | 91.72 | 90.99 | 91.12 |
| YOLO26n-cls adapted (v4) | combined-test | 5025 | 4011 | 79.82 | 77.42 | 78.28 | 77.72 |

All scores use the selected checkpoint and per-image argmax, without the live confidence or temporal gate. Public and custom cohorts should be reported separately: public images account for 95.26% of the pooled test set.

**The comparison table uses the local CPU evaluation for both models.** An independent YOLO reload evaluated all 5,025 test images using Python/Torch/torchvision/Pillow versions matching the saved ResNet evaluation. 8 predicted labels differed from the original Nibi evaluation. The per-source counts are recorded below. Backend and library versions differ; the specific cause of the numerical changes was not isolated. The checkpoint, images and class labels were unchanged.

| Source | Images | Changed labels | Corrected | Regressed |
| --- | --- | --- | --- | --- |
| hagrid | 4787 | 8 | 4 | 4 |
| custom | 238 | 0 | 0 | 0 |

| YOLO evaluation | Public accuracy % | Public macro F1 % | Custom accuracy % | Custom macro F1 % |
| --- | --- | --- | --- | --- |
| Nibi CUDA (archived) | 79.26 | 76.45 | 91.18 | 91.12 |
| Local CPU (report) | 79.26 | 76.51 | 91.18 | 91.12 |

See `evidence/yolo-cpu-verification.json`, `yolo-v4-evaluation.json` (Nibi), and `yolo-v4-cpu-evaluation.json` (final report metrics).

## ResNet versus YOLO: interpretation

- hagrid-test: ResNet macro F1 85.14% versus YOLO 76.51% (ResNet minus YOLO: 8.63 percentage points).
- custom-test: ResNet macro F1 92.74% versus YOLO 91.12% (ResNet minus YOLO: 1.61 percentage points).
- combined-test: ResNet macro F1 85.85% versus YOLO 77.72% (ResNet minus YOLO: 8.13 percentage points).

| Resource / timing | Unit | ResNet18 | YOLO26n-cls |
| --- | --- | --- | --- |
| Trainable parameters | count | 11,180,103.00 | 1,540,071.00 |
| Float32 parameters only | MiB | 42.65 | 5.87 |
| Training checkpoint on disk (includes optimizer) | MiB | 128.06 | 17.82 |
| Peak allocated GPU tensor memory | MiB | 619.99 | 358.81 |
| Full training loop | minutes | 48.84 | 51.01 |
| model_only: median_ms | ms | 93.77 | 25.43 |
| model_only: p95_ms | ms | 130.39 | 35.48 |
| preprocessing_and_inference: median_ms | ms | 103.13 | 32.89 |
| preprocessing_and_inference: p95_ms | ms | 137.92 | 44.59 |

YOLO has 86.22% fewer parameters and uses less peak allocated GPU tensor memory, but its training loop took slightly longer in these runs. ResNet took 3.14 times as long as YOLO at the median for CPU preprocessing plus inference. The tested configurations therefore show an accuracy/resource tradeoff. Keep the working ResNet18 application for the demonstration: it has the higher measured test accuracy and is already integrated with VLC. This is one seed and one shared training recipe, not a claim that all ResNets outperform all YOLO models. YOLO did not receive an architecture-specific hyperparameter search or its default training recipe.

## Final model per-class results

### ResNet18 adapted (v4) — hagrid-test

| Class | Support | Precision % | Recall % | F1 % |
| --- | --- | --- | --- | --- |
| idle | 2640 | 91.33 | 87.80 | 89.53 |
| play | 248 | 77.24 | 83.47 | 80.23 |
| pause | 534 | 79.97 | 91.95 | 85.54 |
| next | 542 | 85.90 | 84.32 | 85.10 |
| previous | 301 | 74.61 | 79.07 | 76.77 |
| mute | 264 | 97.65 | 94.32 | 95.95 |
| unmute | 258 | 82.38 | 83.33 | 82.85 |

### ResNet18 adapted (v4) — custom-test

| Class | Support | Precision % | Recall % | F1 % |
| --- | --- | --- | --- | --- |
| idle | 34 | 86.49 | 94.12 | 90.14 |
| play | 30 | 92.86 | 86.67 | 89.66 |
| pause | 29 | 90.62 | 100.00 | 95.08 |
| next | 33 | 93.33 | 84.85 | 88.89 |
| previous | 38 | 94.59 | 92.11 | 93.33 |
| mute | 39 | 92.68 | 97.44 | 95.00 |
| unmute | 35 | 100.00 | 94.29 | 97.06 |

### YOLO26n-cls adapted (v4) — hagrid-test

| Class | Support | Precision % | Recall % | F1 % |
| --- | --- | --- | --- | --- |
| idle | 2640 | 85.25 | 81.44 | 83.30 |
| play | 248 | 77.53 | 70.97 | 74.11 |
| pause | 534 | 74.14 | 80.52 | 77.20 |
| next | 542 | 64.91 | 75.09 | 69.63 |
| previous | 301 | 59.63 | 63.79 | 61.64 |
| mute | 264 | 91.88 | 94.32 | 93.08 |
| unmute | 258 | 79.83 | 73.64 | 76.61 |

### YOLO26n-cls adapted (v4) — custom-test

| Class | Support | Precision % | Recall % | F1 % |
| --- | --- | --- | --- | --- |
| idle | 34 | 96.97 | 94.12 | 95.52 |
| play | 30 | 96.00 | 80.00 | 87.27 |
| pause | 29 | 93.10 | 93.10 | 93.10 |
| next | 33 | 76.92 | 90.91 | 83.33 |
| previous | 38 | 91.43 | 84.21 | 87.67 |
| mute | 39 | 90.48 | 97.44 | 93.83 |
| unmute | 35 | 97.14 | 97.14 | 97.14 |

The final ResNet makes 17 errors among 238 custom images. Its custom `previous` recall is 35/38 (92.11%); on the added cohort it recognizes 21/21 previous gestures, versus 14/17 on the earlier cohort. The custom `next` class has the lowest recall (28/33, 84.85%). On the public set, `previous` recall is 238/301 (79.07%); 51 previous images are predicted idle. These image-level patterns do not establish live command reliability.

## Training and checkpoint selection

| Model | Nibi job | Epoch selected / completed | Validation selection F1 % | Training loop min | Parameters |
| --- | --- | --- | --- | --- | --- |
| ResNet18 public baseline (v3) | 29033502 | 12 / 17 | 71.11 | 40.03 | 11,180,103 |
| ResNet18 adapted (v3) | 29037237 | 18 / 20 | 90.81 | 47.77 | 11,180,103 |
| ResNet18 adapted (v4) | 29061396 | 16 / 20 | 91.35 | 48.84 | 11,180,103 |
| YOLO26n-cls adapted (v4) | 29386634 | 16 / 20 | 84.70 | 51.01 | 1,540,071 |

The selection score is the mean of two validation macro F1 scores; it is not pooled accuracy or a test score. Training time excludes scheduler wait, module loading and initial model setup. Checkpoint files include optimizer state, so their disk size is not an inference-only model size. Peak GPU allocation is PyTorch tensor allocation, not total device memory.

## Evidence for collecting custom data

| Model | Evaluation partition | Cohort | Accuracy % | Macro F1 % |
| --- | --- | --- | --- | --- |
| ResNet18 adapted (v3) | v3 | custom-test | 89.72 | 89.24 |
| ResNet18 public baseline (v3) | v3 | custom-test | 62.62 | 64.30 |
| ResNet18 adapted (v3) | v4 | custom-added-test | 70.99 | 71.41 |
| ResNet18 adapted (v3) | v4 | custom-test | 79.41 | 79.80 |
| ResNet18 adapted (v3) | v4 | custom-previous-test | 89.72 | 89.24 |
| ResNet18 adapted (v4) | v4 | custom-added-test | 96.95 | 96.75 |
| ResNet18 adapted (v4) | v4 | custom-test | 92.86 | 92.74 |
| ResNet18 adapted (v4) | v4 | custom-previous-test | 87.85 | 87.94 |

Use the v3 public-only versus adapted pair to discuss adding custom training data. Use the matched v4 cohorts to discuss the additional captures. Do not compare v3’s 107-image score with v4’s 238-image score as if the test population were unchanged. Improvements cannot be attributed solely to hand distance or image quality: both sample quantity and recording conditions changed.

## CPU latency

| Architecture | Timing scope | Mean ms | Median ms | p95 ms | Samples |
| --- | --- | --- | --- | --- | --- |
| resnet18 | model_only | 100.42 | 93.77 | 130.39 | 300 |
| resnet18 | preprocessing_and_inference | 109.19 | 103.13 | 137.92 | 300 |
| yolo26n-cls | model_only | 26.87 | 25.43 | 35.48 | 300 |
| yolo26n-cls | preprocessing_and_inference | 34.65 | 32.89 | 44.59 | 300 |

Environment: `{"backend": "PyTorch eager; unfused", "batch_size": 1, "cpu": "11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz", "device": "cpu", "dtype": "float32", "logical_cpus": 8, "python": "3.12.7", "threads": 2, "torch": "2.15.0+cpu", "torchvision": "0.29.2+cpu"}`.

Model-only excludes preprocessing. Pipeline timing includes PIL letterboxing, tensor conversion, model-specific normalization, forward pass, softmax and argmax. Both exclude camera capture, JPEG decoding, rendering and VLC calls. Not live FPS. Warm-up: 20 iterations per round; 3 rounds × 100 measured samples. Seven already decoded validation images (one per class) are cycled. Desktop load and thermal state can affect timing. 

## Figure captions

**dataset-v4.** Final dataset counts by class and split. The two panels use different vertical scales. All curated custom images are retained; class balancing occurs through training sampling.

![dataset-v4](figures/dataset-v4.png)

**learning-resnet18_baseline_v3.** ResNet18 public baseline (v3) training and validation history. The checkpoint is selected by the arithmetic mean of public and custom validation macro F1. Test performance does not select epochs.

![learning-resnet18_baseline_v3](figures/learning-resnet18_baseline_v3.png)

**learning-resnet18_adapted_v3.** ResNet18 adapted (v3) training and validation history. The checkpoint is selected by the arithmetic mean of public and custom validation macro F1. Test performance does not select epochs.

![learning-resnet18_adapted_v3](figures/learning-resnet18_adapted_v3.png)

**learning-resnet18_adapted_v4.** ResNet18 adapted (v4) training and validation history. The checkpoint is selected by the arithmetic mean of public and custom validation macro F1. Test performance does not select epochs.

![learning-resnet18_adapted_v4](figures/learning-resnet18_adapted_v4.png)

**learning-yolo26n_cls_v4.** YOLO26n-cls adapted (v4) training and validation history. The checkpoint is selected by the arithmetic mean of public and custom validation macro F1. Test performance does not select epochs.

![learning-yolo26n_cls_v4](figures/learning-yolo26n_cls_v4.png)

**confusion-resnet18_adapted_v4.** ResNet18 adapted (v4) test confusion matrices. Rows are true labels; columns are predictions. Cells show image counts and row percentages; colors use the same 0–100% scale. These are unthresholded image predictions.

![confusion-resnet18_adapted_v4](figures/confusion-resnet18_adapted_v4.png)

**confusion-yolo26n_cls_v4.** YOLO26n-cls adapted (v4) test confusion matrices. Rows are true labels; columns are predictions. Cells show image counts and row percentages; colors use the same 0–100% scale. These are unthresholded image predictions.

![confusion-yolo26n_cls_v4](figures/confusion-yolo26n_cls_v4.png)

**custom-data-ablation-v3.** Public-only training versus custom-adapted ResNet18 on identical v3 test splits. Both models select checkpoints using public and custom validation. This comparison isolates the training-data strategy within a single seed.

![custom-data-ablation-v3](figures/custom-data-ablation-v3.png)

**additional-captures-v4.** v3 and v4 adapted ResNet18 evaluated on identical cohorts. Added custom images improve results on the new capture conditions, with a small regression on earlier custom and public images. Added-test images come from a session also present in training.

![additional-captures-v4](figures/additional-captures-v4.png)

**resnet-vs-yolo-v4.** ResNet18 and YOLO26n classification under the same Kinesis training recipe and v4 test partitions. Both start with ImageNet weights. This compares two selected models, not extensively tuned architecture families.

![resnet-vs-yolo-v4](figures/resnet-vs-yolo-v4.png)

**model-resource-comparison.** Resource comparison of the final v4 models. GPU allocation is the peak PyTorch-allocated tensor memory during training, not reserved or total GPU memory. CPU pipeline latency includes preprocessing and classification, excludes camera/display/VLC, and uses the same paired benchmark session.

![model-resource-comparison](figures/model-resource-comparison.png)
