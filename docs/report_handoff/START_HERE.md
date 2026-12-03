# Kinesis: writer’s handoff

This folder supplies the completed experimental evidence for the group’s final report, including the **YOLO comparison and paired CPU timings**. It is not the final submission PDF. Start with [the visual overview](index.html), use [RESULTS.md](RESULTS.md) for verified numbers, and use [METHODS.md](METHODS.md) for the implementation explanation. [status.json](status.json) records the evidence checks. No further training is needed for this comparison.

The project author is recording and uploading the demonstration video; the teammate is writing the report. Treat the video as handled by its owner, and insert the supplied YouTube link in the final PDF. Do not invent a URL. Add the group ID and member names from your own submission details.

## What to share and how to use it

Share this entire `report_handoff` folder normally, without compressing it. It contains no captured photographs or model weights. The `index.html` overview opens locally in a browser. Markdown files contain writing notes; CSV tables open in spreadsheet applications; PNG figures can be inserted directly into the report; SVG versions preserve sharp labels when resized. Keep the folder structure if using the overview’s links.

| Material | Contents |
| --- | --- |
| [METHODS.md](METHODS.md) | Collection, split design, model, training, evaluation, VLC integration and limitations |
| [RESULTS.md](RESULTS.md) | Tables, interpretation notes, training records, latency and figure captions |
| [REFERENCES.md](REFERENCES.md) | Primary sources, local evidence mapping and AI acknowledgment guidance |
| [tables/test-metrics.csv](tables/test-metrics.csv) | Full-precision accuracy, macro precision, recall and F1 by model and test cohort |
| [tables/test-per-class.csv](tables/test-per-class.csv) | Per-class precision, recall, F1 and support |
| [tables/dataset-class-counts.csv](tables/dataset-class-counts.csv) | v3/v4 class counts for every source and split |
| [tables/training-runs.csv](tables/training-runs.csv) | Jobs, selected epochs, times, model sizes, checkpoint and dataset hashes |
| [tables/training-curves.csv](tables/training-curves.csv) | Every epoch’s training loss and validation scores |
| [tables/cpu-latency.csv](tables/cpu-latency.csv) | CPU timing summaries, with timing scope stated explicitly |
| [tables/model-resource-comparison.csv](tables/model-resource-comparison.csv) | Side-by-side model size, GPU allocation, training time and CPU latency |
| [diagrams/](diagrams/) | Seven explanatory diagrams (PNG + SVG) with captions in `diagrams/captions.csv`; rebuild with `python -m experiments.build_diagrams` after regenerating the tables |
| [evidence/INDEX.csv](evidence/INDEX.csv) | Original artifact locations and SHA256 checksums of copied evidence |

CSV scores use the 0–1 scale. Displayed report tables use percentages. Increases between percentages are **percentage points**, not relative percentage improvements. The confusion-matrix CSV uses true labels as rows and predicted labels as columns.

## Suggested report structure, matched to the assignment

1. **Title and short overview.** Kinesis uses seven webcam poses to control a local VLC playlist. Describe the completed system, not only a proposed classifier. Include member names, group ID and course information.
2. **Problem and significance — Part 1.** Explain touch-free media control as a practical application of transfer learning. Present potential convenience and accessibility uses as motivations, not measured benefits or a validated accessibility claim. Introduce the six commands and idle state.
3. **Data collection and preparation — Part 1.** Describe the HaGRID subset, two custom contributors, manual capture/curation, all seven classes, public participant grouping, custom capture grouping, the v4 counts and augmentation. Use `diagrams/data-pipeline.png`, `dataset-v4.png` and the class-count table.
4. **Transfer learning and implementation — Part 2.** Explain ResNet18, ImageNet initialization, replacing the 1,000-output classifier with seven outputs, and full-network fine-tuning. Describe the sampling, optimizer, model-selection criterion and computing environment. Use `diagrams/resnet18-transfer.png`, `diagrams/training-procedure.png` and the final v4 learning curve.
5. **Live system — Part 2.** Explain webcam capture, RGB preprocessing, probabilities, confidence/margin and temporal confirmation, idle rearming, cooldown and VLC commands. Distinguish the classifier from the action controller. Use `diagrams/system-overview.png` and `diagrams/gesture-state-machine.png`, plus screenshots from the author’s demo if desired.
6. **Evaluation and discussion — Part 3.** Define accuracy, per-class precision/recall/F1 and macro averaging. Present separate public/custom test metrics, confusion matrices, CPU timings and limitations. Explain the v3 adaptation comparison and the v3/v4 comparison on identical cohorts; `diagrams/evaluation-design.png` summarises all three comparisons on one page.
7. **YOLO bonus.** Compare YOLO26n **classification** against the final adapted ResNet18 using the same v4 partitions and controlled training budget. Use `diagrams/yolo-comparison-design.png` to show what was held fixed, then `resnet-vs-yolo-v4.png` and `model-resource-comparison.png`. Include accuracy/F1, parameter count, training time, memory and the paired CPU timing. Do not claim object-detection performance or report mAP/IoU: these experiments predict one class per full image.
8. **Conclusion, future improvements and video.** State the demonstrated functionality and remaining confusions. Future work can include a genuinely held-out recording session, participant-specific metadata, more varied conditions, and validation-driven tuning. Insert the YouTube demonstration link.
9. **References and AI acknowledgment.** Use the primary sources in REFERENCES. Review the acknowledgment for the actual group workflow.

The assignment allocates 10 marks to Part 1, 20 to Part 2, 10 to Part 3 and up to 5 bonus marks to the YOLO comparison. Its stated deadline is **Friday, December 4, 2026, 11:59 PM ET**. It asks for the implementation `.py`/`.ipynb` files and a detailed PDF report, **without a ZIP**. Its filename example is `COSC_4117EL_A3_G1-*.py` and `COSC_4117EL_A3_G1.pdf`; substitute your actual group ID. Preserve Python package imports when arranging source files. The separate D2L programming standards were not supplied here, so check them before submission. The PDF header says CPSC while its filename examples say COSC; follow the course’s final submission instructions.

## The main findings to explain

- The v3 comparison directly tests the benefit of adding custom images to training. Custom test macro F1 rises from **64.30% to 89.24%** on the same 107 images. Public test macro F1 also rises from **83.09% to 85.58%**. Both models can use custom validation for checkpoint selection; “public-only baseline” describes training, not complete absence of custom information.
- For the expanded v4 test population, the adapted v4 model reaches **92.86% custom accuracy and 92.74% custom macro F1** on 238 images; public accuracy is **87.22%**, public macro F1 **85.14%** on 4,787 images. These are test scores, not the larger validation scores printed during training.
- On exactly the 131 newly added custom test images, macro F1 changes from **71.41% for v3 to 96.75% for v4**. On the 107 earlier custom test images, it changes from **89.24% to 87.94%**. Discuss both. This does not establish that hand distance alone caused the improvement: the number and distribution of training examples also changed.
- The classifier’s output is filtered before dispatching a command. Frame confirmation makes the demo more stable, but the report does not contain a controlled live action-success study. The video is a qualitative demonstration.
- YOLO completes the bonus comparison: public test macro F1 is **76.51%**, custom macro F1 **91.12%**, compared with ResNet’s **85.14%** and **92.74%**. YOLO has **1.54 million parameters versus 11.18 million** and lower measured CPU latency. Keep ResNet for the working VLC demonstration; discuss YOLO as a smaller, faster alternative with lower accuracy under the tested recipe.
- In the paired local CPU benchmark, median preprocessing-plus-inference latency is **103.13 ms for ResNet and 32.89 ms for YOLO**. Both use the same machine, two Torch CPU threads, float32 and batch size one. This is not live camera FPS. Use these paired measurements rather than mixing in the earlier standalone ResNet timing, which was measured under different desktop conditions.

## Corrections and claims to avoid

**There were two custom contributors.** Both used shared participant ID `P001`, and the actual person was not recorded per image. Four capture sessions exist in the manifests. Do not say there was only one human, do not infer per-person sample counts, and do not claim that either person was held out of training. Old frozen metadata and evaluation files retain “one participant” wording because they count recorded IDs; this corrected interpretation takes precedence in the report.

The final custom split is approximately **70/15/15**, with all curated images retained and capture groups kept together. It is not an equal one-third split, and the classes were not reduced to the size of the smallest class. Training uses weighted sampling to balance classes.

The 131 added test images come from the same new recording session that also supplies training/validation images. They are **not a held-out session**. Similar-frame grouping reduces overlap but cannot guarantee independence. Public test participants are held out; custom test people/sessions are not.

The pooled test set contains 4,787 public and 238 custom images. Its score can hide changes in custom performance. Report the two sources separately before the pooled result. The checkpoint selection score is the **mean of source-specific validation macro F1**, not pooled accuracy.

Use the **local CPU YOLO metrics** in RESULTS and the generated tables, matching the ResNet evaluation environment. The archived Nibi GPU evaluation has public macro F1 76.45%; the local CPU repeat has 76.51%. Eight public predictions changed (four corrected, four regressed); custom predictions are identical. Accuracy is unchanged. Both original records are preserved, and RESULTS documents the backend/library-version differences. Do not mix the two confusion matrices or F1 values in one results table.

One seed was trained per configuration. Avoid claims of statistical significance, broad generalization to unseen custom users, or universal superiority of an architecture. Revised datasets reuse images from earlier exploratory experiments; this is a development evaluation, not an external blind test.

Do not turn CPU inference timing into a measured webcam FPS claim. Camera capture, drawing the display and communicating with VLC are not included. Actual action response includes the deliberate confirmation hold and rearming behavior.

## Reproducing the completed handoff

The generated results, tables and figures are refreshed by `experiments/build_report_handoff.py`; the writing notes in this file, METHODS and REFERENCES are maintained separately. Frozen datasets and training artifacts are never edited by the generator.

The YOLO run is `checkpoints/yolo26n-cls-full-dataset-v4-29386634`. Both final architectures selected epoch 16 from 20 completed epochs. The following command regenerates the tables and figures from the saved evidence; it does not retrain or rerun timing:

```bash
.venv/bin/python -B -m experiments.build_report_handoff \
  --yolo-run checkpoints/yolo26n-cls-full-dataset-v4-29386634 \
  --yolo-cpu-evaluation data/processed/test_results_v4/yolo-cpu-verification \
  --benchmark data/processed/test_results_v4/cpu-benchmark-resnet18-yolo26n.json
```

The original paired timing command was:

```bash
data/processed/yolo_runtime/env/bin/python -B -m experiments.benchmark_classifiers \
  --checkpoint checkpoints/adapted-full-dataset-v4-29061396/best.pt \
  --checkpoint checkpoints/yolo26n-cls-full-dataset-v4-29386634/best.pt \
  --output data/processed/test_results_v4/cpu-benchmark-resnet18-yolo26n.json
```

The benchmark intentionally refuses to overwrite an existing result. A new timing experiment needs a new output filename; ordinary report regeneration uses the saved measurement above. The local verification evaluation also uses the isolated YOLO environment and the existing selected checkpoint, with `experiments.evaluate_comparison --device cpu --split test`.

The evidence folder preserves aggregate evaluation records and training configuration/history/summary files byte-for-byte. Read its correction note before quoting prose from older JSON files. No training outcomes should be inferred from the tiny diagnostic smoke run.
