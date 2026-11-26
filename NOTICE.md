# Provenance

This repository packages the project's independently implemented, table-defined CAMUS U-Net 1 baseline: six encoder levels, five independent decoder stages, nearest-neighbour upsampling, no normalization/dropout, and 1,976,644 parameters. It preserves the selected baseline's tensor names and numerical operations.

Dataset/architecture reference: Leclerc et al., *Deep Learning for Segmentation Using an Open Large-Scale Dataset in 2D Echocardiography*, IEEE TMI 2019. DOI: https://doi.org/10.1109/TMI.2019.2900516

The architecture investigation also consulted https://github.com/GKalliatakis/camus-segmentation-pytorch at commit `e529fa750d25943b17c55fda2c61626bb46ef45b`. That repository's implementation differs in decoder sharing and upsampling. Its source files are not bundled here; this release is not advertised as that implementation or an exact reproduction of published challenge performance.

The measured checkpoint used a user-authorized CAMUS mirror: https://www.kaggle.com/datasets/mykcs01/camus-public-20250702 . The mirror was not authenticated as a complete official-source transfer. Obtain image data separately under the provider's terms. The supplied split manifest records the project's local partition and is not asserted to match the official challenge partition.

The release contains original project code and research metadata. A project-wide code license has not yet been selected; this notice does not assign a new license to third-party software or CAMUS data.
