# Licenses

| Component | License |
|---|---|
| Own code (`v3_work/`, `experiments/`, `face_embedding/`, `v2_work/`, `faceBench/`, `figures/`, `tools/`) | MIT, see `LICENSE` |
| Protocols, aggregated results and the training records of FORMA-Open (`training_records/FORMA-Open`) | CC BY 4.0 |
| FORMA-Open and FORMA-DGCNN-Open weights (`weights/`) | not included: license review pending; `weights/` holds their documentation and configuration |
| Subject splits and pair lists | CC BY 4.0 for the selection and arrangement made by the authors only; the identifiers and the data they refer to remain under the terms of their providers |
| `diffusion-net/` | MIT, see `diffusion-net/LICENSE` |

Not included, with the reason (the loaders in `v3_work/mm/` read the official releases, which must be obtained from their providers; `release/LICENSE_MATRIX.md` gives the terms):

| Asset | Reason |
|---|---|
| BFM 2009 (3DDFA crop) and BFM 2019 models and meshes | license agreements that restrict redistribution and derivatives |
| FaceScape bilinear model and meshes | license agreement forbids distribution |
| FLAME 2020 | license forbids distribution without permission |
| FaMoS scans and registrations | license forbids redistribution |
| HIFI3D model and meshes | model terms not verified |
| FaceVerse model and meshes | no license declared for the model |
| NoW images, scans and landmarks | benchmark terms; the test scans are held by the benchmark |
| Ava-256 and Multiface captures | CC BY-NC 4.0 allows non-commercial sharing; not included by choice of the authors (captures of real people) |
| `FLAME_masks.pkl` (FLAME 2023 `face` region) | terms not declared |
| Ground-truth matrices and the unified reference space | derived from the sources above; the included code recomputes them (`README.md`) |
| FORMA-Compact and FORMA-Full weights | trained also on BFM 2009 (Compact) or on BFM 2019, FaMoS and other non-open sources (Full) |
| FORMA-DGCNN-Open seeds other than 1234 | not planned for release; seed 1234 (the paper rows and the calibration) is pending license review |
| Responses and stimuli of the human study | personal data of the participants |
