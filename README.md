# Land-cover-classification

Land cover classification on the EuroSAT dataset using transfer learning in MATLAB (Deep Network Designer).

The EuroSAT dataset is available here: https://github.com/phelber/EuroSAT

## Approach

Four pretrained CNNs (GoogLeNet, ResNet-50, ShuffleNet, MobileNet-v2) were fine-tuned via transfer learning on a 10-class subset of EuroSAT (Sentinel-2 imagery): 2000 images for training/validation (70/30 split) and 2000 held out for testing. All models were trained with identical settings (SGDM optimizer, batch size 10, 3 epochs, learning rate 1e-4) to keep results comparable. Target: at least 85% test accuracy.

## Results

| Model | Test accuracy |
|---|---|
| ResNet-50 | **87.2%** |
| ShuffleNet | 83.3% |
| GoogLeNet | 81.7% |
| MobileNet-v2 | 81.4% |

ResNet-50 was the only model to reach the 85% target. All four models struggled with the same two failure modes: annual and permanent crops look visually similar and are often confused, and rivers/highways are thin, elongated features that get mixed up with each other. Model depth alone didn't predict accuracy — ResNet-50 and ShuffleNet have a comparable number of layers but performed quite differently, while the deeper MobileNet-v2 ended up matching the much simpler GoogLeNet.
