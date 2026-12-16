# Fibers Dataset

This project generates a fibers dataset from skeletons for volumetric annotation of Herculaneum papyri.

## Installation

To set up the environment, run the following commands:

```bash
conda env create -f environment.yml
conda activate fibers-dataset
```

Copy your WebKnossos Auth Token into a `token.txt` file in this folder.

## Secure WebKnossos connection

These standalone utilities use the legacy WebKnossos 0.16.2 SDK. The former
`dl.ash2txt.org:8080` service is retired; it is no longer a default connection.
Pass `--wk_url https://YOUR-WEBKNOSSOS-HOST` for a compatible HTTPS deployment.
All four utilities require this argument and reject remote plaintext HTTP before
sending an authentication token.

For an HTTP-only service, first open an encrypted SSH forward using an account
authorized on its host (replace the user, host and service port):

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18080:127.0.0.1:8080 USER@YOUR-WEBKNOSSOS-HOST
```

Keep that terminal open and pass `--wk_url http://127.0.0.1:18080`. The NML example
retains its historical server metadata; the explicit `--wk_url` selects the
connection used by these scripts. Do not disable certificate verification; install
your organization's trusted CA when using a private HTTPS service.

## Example Usage
```bash
python fibers-dataset-generator.py --nml_path fibers_s5_06500z_02000y_04000x_500_v03.nml --output_folder output --wk_url https://YOUR-WEBKNOSSOS-HOST
python hz-vt-generator.py --nml_path fibers_s5_06500z_02000y_04000x_500_v03.nml --output_folder output --radius 2 --workers 1 --wk_url https://YOUR-WEBKNOSSOS-HOST
```

Select an appropriate number of workers considering your computer memory, number of processors and the annotation size.

The example annotation was done by Elian Rafael Dal Prá


