# Cartoon Me! – Creative Photo Filter Studio

Cartoon Me! is a local Streamlit + OpenCV photo filter studio that transforms photographs into artistic styles with live previews, fine-grained per-filter controls, and a session Result Tray.

## Supported Python

- **Python 3.10 – 3.13** (recommended; see `.python-version`).
- Older or newer Python versions (such as 3.14/3.15) may require building OpenCV/NumPy from source or newer package wheels.

## Quick Start

### Windows

Double-click **`#1 - Start App (Windows).bat`**, or run from a terminal:

```bat
"#1 - Start App (Windows).bat"
```

To reset `.venv` and local caches before zipping/sharing, double-click **`#2 - Clean & Reset (Windows).bat`**.

### macOS / Linux

Double-click **`#1 - Start App (Mac).command`** on macOS, or run from a terminal:

```bash
"./#1 - Start App (Mac-Linux Terminal).sh"
```

To reset `.venv` and local caches on macOS, run **`#2 - Clean & Reset (Mac).command`**.

Both `#1` launchers automatically create `.venv` if needed, install `requirements.txt`, and start the app via `python -m streamlit run app.py`.

## Running Tests

Run the full test suite from the project root:

```bash
python -m pytest -v
```

Or directly (when your virtual environment is activated):

```bash
pytest -v
```

## Project Structure

```text
cartoon-me-main/
├── #1 - Start App (Mac).command           # macOS double-click launcher
├── #1 - Start App (Mac-Linux Terminal).sh # macOS/Linux terminal launcher
├── #1 - Start App (Windows).bat           # Windows one-click launcher
├── #2 - Clean & Reset (Mac).command       # macOS cache & venv cleanup
├── #2 - Clean & Reset (Windows).bat       # Windows cache & venv cleanup
├── .streamlit/
│   └── config.toml        # Headless server & usage stats disabled
├── assets/                # Filter preview & banner images
├── filters/               # Image filter modules + registry
│   ├── cartoon.py
│   ├── halftone.py
│   ├── neonglow.py
│   ├── pixel.py
│   ├── pop_art.py
│   ├── registry.py
│   ├── sketch.py
│   ├── vintage_film.py
│   └── watercolor.py
├── scripts/               # Benchmark utility
├── tests/                 # Unit, regression, and tray tests
├── utils/                 # Image, cache, and Result Tray helpers
├── app.py                 # Streamlit UI
├── PRESENTATION_SCRIPT.md # Team presentation script & technical guide
├── pytest.ini             # Pytest discovery & pythonpath config
├── requirements.txt       # Pinned dependency ranges (opencv-python-headless)
└── .python-version        # Default Python version (3.13)
```

## How to Add a Filter

1. Create `filters/<your_filter>.py` implementing `apply_<your_filter>(image, intensity=50, **kwargs)`:
   - Input: RGB `uint8` NumPy array of shape `(H, W, 3)` (never mutate it).
   - Output: same-shape RGB `uint8` NumPy array.
   - `intensity` is `0`–`100` (`0` returns an independent copy of the original; `100` is the strongest effect).
   - Optional parameters must have defaults reproducing the standard look.
2. Add an entry to `FILTERS` in `filters/registry.py` (module, function, description, and optional `params` slider specs).
3. Add unit tests in `tests/test_<your_filter>.py`.

## Troubleshooting

- **Python version too new / wheel build errors**: Install Python 3.10–3.13 (e.g., 3.13) and run `#2 - Clean & Reset (Windows).bat` (or remove `.venv`), then re-run `#1 - Start App`.
- **Dependency install fails**: Ensure you have an active internet connection and up-to-date `pip` (`python -m pip install --upgrade pip`), then run `pip install -r requirements.txt`.
- **Port already in use (8501)**: Stop any running Streamlit process or launch with `python -m streamlit run app.py --server.port 8502`.
- **Running `python app.py` directly fails**: Streamlit apps must be started via `#1 - Start App (Windows).bat`, `#1 - Start App (Mac).command`, `./#1 - Start App (Mac-Linux Terminal).sh`, or `python -m streamlit run app.py`.
