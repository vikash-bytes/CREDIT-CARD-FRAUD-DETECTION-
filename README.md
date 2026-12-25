# Credit Card Fraud Detection

Compare logistic regression and a neural network on synthetic transactions, score individual records or CSV batches, and explore K-Means clusters. Adjust the threshold to see how precision, recall and confusion counts change.

[Project article](https://www.linkedin.com/pulse/credit-card-fraud-detection-what-accuracy-can-hide-vikash-kumar-wrnlc/) · [Workflow diagram](workflow.png)

## Demo

![Synthetic-data model comparison showing precision, recall, and F1](fraud-dashboard-demo.jpg)

## Getting started

```sh
git clone https://github.com/vikash-bytes/CREDIT-CARD-FRAUD-DETECTION-.git fraud-dashboard
cd fraud-dashboard
```

Requires Python 3.11 or later. From the cloned repository:

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in PowerShell. Then run:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python -m streamlit run app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501`.

## Run with Nix

With Nix and a configured Nixpkgs channel, run these commands from the repository root. `shell.nix` uses the Nixpkgs revision selected by your environment.

```sh
nix-shell
python -m unittest -v
python -m streamlit run app.py --server.address 127.0.0.1
```

## Packages and standalone use

This repository is a standalone application. Use the source checkout or source archive described below as the installation unit. Startup needs the local runtime and project dependencies. Google AI Ultra sign-in is unnecessary because the app makes no Google AI requests.

## Permissions and containerization

The image runs as a non-root user. The port mapping restricts access to the local machine.

```sh
docker build -t fraud-dashboard:local .
docker run --rm --cap-drop=ALL --security-opt=no-new-privileges -p 127.0.0.1:8501:8501 fraud-dashboard:local
```

The app needs read access to its files. Keep tokens and personal data out of the build context. Use fictional transactions and CSVs without card numbers or personal information.

## Development

Run `python -m unittest -v` before submitting changes. `model.py` holds generation, validation, training, scoring and evaluation. `app.py` renders the Streamlit interface.

Use a standalone clone outside any monorepo. Run the commands from its root so Python resolves `model.py`. The CSV columns are `amount`, `hour` (0–23), `transactions_last_hour`, `distance_km` and `online` (0 or 1). The scoring tab provides a downloadable sample.

## Contributing

Fork the repository on GitHub, clone your fork and create a branch:

```sh
git switch -c docs/improve-setup
git status --short
```

Run the checks under **Development** before opening a pull request. Include the problem, what changed and how you tested it. For changes made with a coding agent, you can share a short, reviewed summary in the pull request. Include the goal, commands and test results. Remove credentials, private prompts, local paths and personal data from logs or screenshots.

## Build from release source

Use a verified commit SHA or an existing release tag to create a source archive:

```sh
git archive --format=zip --output=project-source.zip HEAD
```

Replace `HEAD` with an existing release tag or the verified commit you intend to build. Extract the archive and run the build commands from its root.

Build on your target OS using Python 3.11+ in an activated virtual environment:

```sh
python -m pip install -r requirements.txt pyinstaller==6.22.3
python -m PyInstaller --onedir --name fraud-dashboard --collect-all streamlit --collect-all altair --add-data "app.py:." launch_dashboard.py
```

Keep the entire resulting `dist/fraud-dashboard/` directory together. Run `./dist/fraud-dashboard/fraud-dashboard` on Linux/macOS or `.\dist\fraud-dashboard\fraud-dashboard.exe` on Windows, then open `http://127.0.0.1:8501/_stcore/health` to check startup or `http://127.0.0.1:8501` for the dashboard.

## License

This project's source is licensed under [Apache License 2.0](LICENSE). Bundled dependencies have their own licenses and notices.

## Supply-chain hardening

Use a dedicated virtual environment and review changes to `requirements.txt`. It lists version ranges. For a reproducible deployment, resolve and review a lockfile with hashes for the target OS and Python version, and install with pip's `--require-hashes`. Pin the base image by digest for reproducible production builds.
