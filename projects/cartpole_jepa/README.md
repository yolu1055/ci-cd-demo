## Development Environment

This project uses the shared Conda environment provided
by the repository.

From the repository root, run:

```bash
conda env create -f environment.yml
conda activate ci-cd-demo
python -m pip install -e "./projects/cartpole_jepa[dev]"
```

## Quick Start

```bash
cartpole-jepa --debug
```

## Training

```bash
cartpole-jepa
```

## Testing

```bash
cd projects/cartpole_jepa
python -m pytest tests/ -v
```