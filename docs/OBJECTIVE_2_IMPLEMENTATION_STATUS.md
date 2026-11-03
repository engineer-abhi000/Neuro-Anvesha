# Objective 2 Implementation Status

**As of:** 2026-11-02
**Objective:** Improve the selected Objective 1 model using transfer learning, fine-tuning, data augmentation, and hyperparameter optimization.

## Existing suppor

| Capability | Current implementation | Status / limit |
|---|---|---|
| Pretrained initialization | Torchvision factories accept `pretrained=True` for all three models. | Model-construction capability exists, but `run_experiment()` explicitly rejects pretrained weights. Enabling it in the training path requires a scoped implementation change and an approved download/data policy. No weights have been downloaded. |
| Fine-tuning | All parameters in the constructed models remain trainable. | Full-model gradient updates are possible in the lower-level trainer; there is no configurable freeze/unfreeze schedule, staged fine-tuning, or optimizer parameter-group support. |
| Augmentation | Training-only horizontal flip probability is configurable and defaults to zero. Evaluation transforms are deterministic. | No other augmentation family or medically reviewed augmentation policy exists. Horizontal reflection changes laterality and must remain disabled absent protocol justification. |
| Optimizers and schedulers | Adam, SGD, StepLR, and ReduceLROnPlateau are implemented/configurable. | These are available choices, not experimentally selected settings. |
| Hyperparameter handling | Learning rate, optimizer-related settings, scheduler settings, epochs, batch size, and early stopping are configurable. | No automated search, search-space definition, trial scheduler, or HPO result tracking is implemented. |
| Reproducibility | Python/NumPy/PyTorch seeding, deterministic-mode request, config/history/checkpoint metadata, and device/software metadata are recorded. | Deterministic behavior is not guaranteed bitwise across hardware/builds. Controlled runs and replication remain unperformed. |
| Controlled comparisons | Same-config multi-model benchmark exists for Objective 1. | No Objective 2 paired/ablative comparison runner or HPO workflow is implemented. |

## Reproducible Objective 2 preparation template

Do not choose the Objective 2 target architecture until an approved Objective 1 baseline has been run and reviewed. Once governance gates are cleared, prepare a predeclared experiment record for each condition. The fields below are a protocol template, not an instruction to execute it and not an assertion that these settings are optimal.

| Field | Record before execution |
|---|---|
| Base model | Selected only after Objective 1 review; architecture identifier and torchvision version |
| Data reference | Manifest path, SHA-256, dataset version, approved split revision, inclusion/exclusion policy |
| Initialization | Random initialization or a named pretrained weight enum and its source/checksum; verify redistribution/download terms |
| Trainable layers | Exact layer names and freeze/unfreeze schedule; currently unsupported by the experiment runner |
| Augmentation | Transform, probability/parameters, rationale for MRI interpretation, and confirmation that validation/test remain deterministic |
| Optimizer | Adam or SGD, learning rate, weight decay, momentum where applicable |
| Scheduler | None, StepLR, or ReduceLROnPlateau and all parameters |
| Search plan | Predeclared finite grid/trial budget, selection metric, seed policy, and compute budget; currently no HPO engine |
| Selection | Validation macro F1 as one possible predeclared metric; no use of test metrics for tuning/model selection |
| Reproducibility | Run ID, code revision, config file/hash, seed, device/runtime, package versions, timestamps, checkpoint/history paths |

For fair Objective 2 comparisons, vary one declared factor at a time or use a preregistered factorial design; keep manifest, split, preprocessing, seed policy, and evaluation definitions aligned. Repeat seeds if the approved protocol calls for variability estimates. Do not tune against the provisional test split.

## Readiness and demonstration

Objective 2 can be demonstrated as a **preparation plan and partial configuration capability**: available optimizers/schedulers, pretrained model constructors, optional training augmentation, and reproducibility metadata can be shown. Do not describe transfer learning/fine-tuning workflows or HPO as complete. There are no Objective 2 experiments or optimization results.

Before implementation or execution, resolve dataset governance and split approval. Then make the required scoped changes for pretrained initialization in the runner, layer freezing/unfreezing, the approved augmentation set, and controlled search/ablation logging; add synthetic regression tests; and obtain approval for real-data compute. No such changes or expensive runs are included in this Phase 1 documentation update.


