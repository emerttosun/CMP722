# CMP722 - Assignment : Self-Supervised Learning vs Fine-Tuning

**Author:** Erkani Mert Tosun
**Course:** CMP722 - Computer Vision

## Project Description
This project investigates the effectiveness of different training strategies on the CIFAR-10 dataset using ResNet-18:
1.  **Training from Scratch (Baseline)**
2.  **Fine-Tuning (ImageNet Pretrained)**
3.  **Self-Supervised Learning (SimCLR-style Pretraining)**

## Results
| Method | Accuracy |
| :--- | :--- |
| **Fine-Tuning** | **81.30%** |
| Baseline | 67.63% |
| SSL + Linear Probe | 56.25% |

## How to Run
1. Install dependencies:
   ```bash
   pip install torch torchvision scikit-learn matplotlib