# MoMu-FL

MoMu-FL (Momentum-driven Multimodal Federated Learning) is a multimodal federated learning framework for fault diagnosis.

## Highlights
- Multimodal feature extraction and fusion with unified global-head supervision
- Optional uncertainty modeling to improve robustness
- Server-side momentum aggregation (FedAvgM) for stable training under Non-IID and missing modalities

## Quick start
From the project root:

`powershell
cd .\\src
python main.py --help
`

## Outputs
Training artifacts are written to uns/ (TensorBoard) and save/ (checkpoints) under src/ by default.

## License
Add a license if you plan to open-source this repository.