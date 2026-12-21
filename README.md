# CI/CD Demo

A Python monorepo demonstrating collaborative software development,
automated testing, code quality enforcement, and continuous integration.

All subprojects share a unified Conda development environment and
common code quality standards. Each subproject maintains its own
source code, tests, and packaging configuration.

## Table of Contents

- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Environment Management](#environment-management)
- [Development Workflow](#development-workflow)
- [Code Quality Standards](#code-quality-standards)
- [Pre-commit Hooks](#pre-commit-hooks)
- [Unit Testing](#unit-testing)
- [Test Coverage](#test-coverage)
- [Continuous Integration](#continuous-integration)
- [Pull Request Guidelines](#pull-request-guidelines)
- [Troubleshooting](#troubleshooting)

## Repository Structure

```text
ci-cd-demo/
├── .github/
│   ├── workflows/
│   │   └── ci.yml
│   ├── CODEOWNERS
│   └── pull_request_template.md
├── projects/
│   └── calculator/
│       ├── src/
│       ├── tests/
│       ├── pyproject.toml
│       └── README.md
├── .gitignore
├── .pre-commit-config.yaml
├── .pylintrc
├── environment.yml
├── requirements.txt
├── requirements-dev.txt
├── ruff.toml
└── README.md
```

### Configuration Files

| File | Purpose |
|---|---|
| `environment.yml` | Shared Conda environment |
| `requirements.txt` | Runtime dependencies for the shared environment |
| `requirements-dev.txt` | Development and testing dependencies |
| `ruff.toml` | Formatting and linting rules |
| `.pylintrc` | Naming and documentation requirements |
| `.pre-commit-config.yaml` | Local Git hooks |
| `.github/workflows/ci.yml` | GitHub Actions workflow |
| `pyproject.toml` | Subproject packaging and test configuration |

## Getting Started

### 1. Prerequisites

Install the following tools:

- Git
- Miniconda or Anaconda

Configure your GitHub SSH access and Git identity before contributing.

### 2. Clone the Repository

```bash
git clone git@github.com:yolu1055/ci-cd-demo.git
cd ci-cd-demo
```

Unless otherwise specified, run all commands from the repository root.

### 3. Create the Development Environment

```bash
conda env create -f environment.yml
```

This installs Python 3.11 and the shared runtime and development
dependencies.

### 4. Activate the Environment

```bash
conda activate ci-cd-demo
```

### 5. Install Git Hooks

```bash
pre-commit install
```

Run this command once for each new clone of the repository.

### 6. Verify the Installation

```bash
python -m pip check
pre-commit run --all-files
python -m pytest projects/calculator/tests/ -v
```

Resolve any errors before starting development.

## Environment Management

### Activate the Environment

Activate the shared environment at the beginning of each
development session.

```bash
conda activate ci-cd-demo
```

### Update Dependencies

After pulling changes to the requirements files, run:

```bash
python -m pip install -r requirements-dev.txt
```

If the Conda environment configuration changes, run:

```bash
conda env update -f environment.yml
```

### Add New Dependencies

- Add shared runtime dependencies to `requirements.txt`.
- Add development tools to `requirements-dev.txt`.
- Declare package-specific runtime dependencies in the
  corresponding `pyproject.toml`.
- Verify that new dependencies are compatible with existing projects.

Check dependency compatibility:

```bash
python -m pip check
```

## Development Workflow

### 1. Update the Main Branch

```bash
git switch main
git pull --ff-only origin main
```

### 2. Create a Development Branch

```bash
git switch -c feature/my-feature
```

Recommended branch naming conventions:

| Prefix | Purpose |
|---|---|
| `feature/` | New functionality |
| `fix/` | Bug fixes |
| `refactor/` | Code or architecture improvements |
| `ci/` | CI pipeline changes |
| `docs/` | Documentation changes |
| `chore/` | Maintenance tasks |

### 3. Implement and Test Changes

Add or update unit tests for new functionality and bug fixes.

Run the relevant tests locally before pushing changes.

### 4. Stage and Review Changes

```bash
git status
git add <file>
git diff --cached
```

### 5. Commit Changes

```bash
git commit -m "feat: add new functionality"
```

Pre-commit hooks automatically run during the commit process.

### 6. Push Changes

```bash
git push -u origin feature/my-feature
```

For subsequent commits on the same branch:

```bash
git push
```

### 7. Create a Pull Request

Create a pull request targeting `main`.

Include a summary of the changes, testing performed, and any
important compatibility considerations.

### 8. Synchronize with Main

If the development branch is behind `main`, update it using rebase.

Run the following commands from your development branch:

```bash
git fetch origin
git rebase origin/main
```

Resolve any conflicts and verify the changes.

If the branch has already been pushed and the rebase rewrote
its history, update your remote development branch:

```bash
git push --force-with-lease
```

Coordinate with other contributors before rewriting a shared branch.

### 9. Clean Up After Merge

After confirming that the pull request has been merged, delete
the remote development branch and run:

```bash
git switch main
git pull --ff-only origin main
git fetch --prune origin
```

Verify that the merged changes are present before deleting the
local development branch.

```bash
git branch -D feature/my-feature
```

## Code Quality Standards

All Python projects follow common code quality requirements.

### Naming Conventions

- Use descriptive names.
- Use snake_case for functions and variables.
- Function arguments and local variable names must contain at
  least three characters.
- Use descriptive names for loop and comprehension variables.

### Type Annotations

Provide type annotations for function parameters and return values.

```python
def square(value: float) -> float:
    """Return the square of a number.

    Args:
        value: The number to square.

    Returns:
        The square of the input value.
    """
    return value * value
```

### Documentation

Use Google-style docstrings for public functions.

Document the following sections where applicable:

- `Args`
- `Returns`
- `Raises`

Use inline comments to explain non-obvious implementation
decisions and assumptions.

### Manual Quality Checks

Check code quality:

```bash
ruff check .
```

Apply supported automatic fixes:

```bash
ruff check --fix .
```

Format Python files:

```bash
ruff format .
```

Check formatting without modifying files:

```bash
ruff format --check .
```

Check Calculator naming conventions and docstrings:

```bash
python -m pylint \
    --rcfile=.pylintrc \
    projects/calculator/src/calculator \
    projects/calculator/tests
```

## Pre-commit Hooks

Git hooks automatically check staged Python files before each commit.

| Hook | Responsibility | Automatic Fix |
|---|---|---|
| Ruff Check | Linting and type annotation checks | Supported fixes |
| Ruff Format | Code formatting | Yes |
| Pylint | Naming and docstring checks | No |

Keep the shared Conda environment activated when committing code.

### Run All Hooks Manually

```bash
pre-commit run --all-files
```

### Handle Automatically Modified Files

If a hook modifies files, Git stops the commit.

Review the changes:

```bash
git diff
```

Stage the corrected files and retry:

```bash
git add <file>
git commit -m "feat: add new functionality"
```

## Unit Testing

Run the Calculator test suite:

```bash
python -m pytest projects/calculator/tests/ -v
```

Run a specific test file:

```bash
python -m pytest projects/calculator/tests/test_operations.py -v
```

Run a specific test function:

```bash
python -m pytest projects/calculator/tests/test_operations.py::test_add -v
```

## Test Coverage

### Coverage Requirements

| Metric | Minimum Coverage |
|---|---:|
| Overall coverage | 80% |
| Incremental coverage | 92% |

### Generate a Coverage Report

Enter the Calculator project directory:

```bash
cd projects/calculator
```

Run the test suite with coverage reporting:

```bash
python -m pytest tests/ -v \
    --cov=src/calculator \
    --cov-report=term-missing \
    --cov-report=xml:coverage.xml \
    --cov-fail-under=80
```

### Check Incremental Coverage

Generate the coverage report before running this check.

```bash
git fetch origin

diff-cover coverage.xml \
    --compare-branch=origin/main \
    --fail-under=92
```

Return to the repository root:

```bash
cd ../..
```

## Continuous Integration

GitHub Actions runs automatically on:

- Pull requests targeting `main`.
- New commits pushed to `main`.
- Manual workflow execution.

The Calculator CI pipeline includes:

1. Repository checkout.
2. Python environment setup.
3. Dependency installation.
4. Ruff linting.
5. Formatting validation.
6. Pylint naming and documentation checks.
7. Unit tests and overall coverage checks.
8. Incremental coverage checks for pull requests.

All required CI checks must pass before merging.

## Pull Request Guidelines

### Pull Request Requirements

- Create a dedicated branch for each independent change.
- Keep pull requests focused and reviewable.
- Complete the pull request template.
- Describe the motivation and implementation.
- Provide relevant testing and validation results.
- Add or update unit tests where applicable.
- Keep documentation up to date.
- Resolve all review conversations.
- Keep the development branch up to date with `main`.
- Pass all required CI checks.
- Obtain approval from the designated code owner.
- Use squash merging.

### Code Ownership

Code ownership is defined in the
[CODEOWNERS](.github/CODEOWNERS) file.

GitHub automatically requests reviews from the relevant
code owners for pull requests that are ready for review.

All contributors must follow the repository's code review
and approval requirements.

### Pull Request Template

All new pull requests should follow the
[Pull Request Template](.github/pull_request_template.md).

Provide sufficient information for reviewers to understand
the changes and reproduce the validation process.

## Troubleshooting

### Verify the Active Python Environment

```bash
which python
python --version
conda env list
```

### Check for Dependency Conflicts

```bash
python -m pip check
```

### Reinstall Git Hooks

After recreating or changing the Conda environment:

```bash
conda activate ci-cd-demo
pre-commit install
```

### Verify Git Hooks

```bash
pre-commit run --all-files
```

### VS Code Interpreter

Use `Python: Select Interpreter` from the Command Palette
and select the `ci-cd-demo` Conda environment.
