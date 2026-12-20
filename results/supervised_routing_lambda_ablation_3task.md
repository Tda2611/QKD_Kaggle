# Supervised Quantum Routing – Lambda Ablation

Dataset: CUB-200-2011  
Tasks: 3 tasks, 20 classes/task  
Seed: 1993  
Backbone: ViT-B/16-IN21K  
Adapter: QuanTA  
Task representation: functional  

## Results

| Lambda route | Classifier alignment | Average Accuracy (%) | Forgetting (%) | Final routing accuracy (%) |
|---:|:---:|---:|---:|---:|
| 0.2 | True | 96.403 | 2.050 | 33.98 |
| 0.5 | True | **96.473** | **1.880** | 35.09 |
| 1.0 | True | 96.433 | 1.965 | 33.68 |
| 0.2 | False | 92.353 | 7.065 | 33.45 |
| 0.5 | False | 92.297 | 7.340 | 33.16 |
| 1.0 | False | 92.080 | 8.195 | 32.98 |

## Best configuration

```text
lambda_route = 0.5
classifier_alignment = true
Average Accuracy = 96.473%
Forgetting = 1.880%
```

## Interpretation

With classifier alignment enabled, `lambda_route=0.5` is the best setting, but the improvement over `lambda_route=0.2` is small:

```text
Accuracy: +0.070 percentage points
Forgetting: -0.170 percentage points
```

Without classifier alignment, all settings fall to approximately 92% accuracy and forgetting rises to 7–8%. This confirms that classifier alignment is currently the dominant source of performance improvement.

The final routing accuracy remains close to the random 3-task level of 33.33%. Therefore, supervised routing has not yet demonstrated a strong independent routing contribution.

## Conclusion

The recommended configuration for the current pipeline is:

```text
QuanTA + QKD + functional task representation
+ supervised quantum routing (lambda_route=0.5)
+ classifier alignment
```

This result should be reported as the best current configuration, while clearly stating that the routing gain is modest and depends strongly on classifier alignment.
