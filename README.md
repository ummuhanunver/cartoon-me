# Cartoon Me! – Creative Photo Filter Studio

Cartoon Me! is a local Streamlit + OpenCV photo filter studio that transforms photographs into artistic styles. It provides live previews, customizable filter settings, and a Gallery where users can manage and download their processed images.

## Supported Python

- **Python 3.10–3.13** (recommended; see `.python-version`).
- Python 3.13 is the default project version.
- Other Python versions may require compatible NumPy and OpenCV wheels.

## Available Filters

Cartoon Me! currently supports five artistic filters:

- **Cartoon** – Transforms photos into bold cartoon illustrations.
- **Pencil Sketch** – Creates a hand-drawn pencil effect.
- **Pixel Art** – Converts photos into retro pixel-style artwork.
- **Neon Glow** – Adds vibrant neon lighting and glowing effects.
- **Pop Art** – Applies bold colors and comic-book-inspired styling.

Each filter has its own adjustable settings and presets, allowing users to customize the final result.

## Quick Start

### Windows

Double-click **`#1 - Start App (Windows).bat`**, or run from a terminal:

```bat
"#1 - Start App (Windows).bat"
```

To clean the virtual environment and local caches before sharing the project, double-click:

**`#2 - Clean & Reset (Windows).bat`**

### macOS / Linux

On macOS, double-click **`#1 - Start App (Mac).command`**.

Alternatively, run from a terminal:

```bash
"./#1 - Start App (Mac-Linux Terminal).sh"
```

To clean the virtual environment and local caches on macOS, run:

**`#2 - Clean & Reset (Mac).command`**

Both launchers automatically create `.venv` if needed, install the dependencies listed in `requirements.txt`, and start the application using:

```bash
python -m streamlit run app.py
```

## Gallery

The Gallery allows users to manage their processed images.

Users can:

- View processed images.
- Filter and browse Gallery entries.
- Download individual images.
- Delete individual images.
- Clear the Gallery.

Gallery images are stored in temporary, session-specific directories on the local machine. They are not permanent storage and are not deleted immediately when the application closes.

A cleanup helper is configured to remove session folders older than 24 hours when cleanup runs. The Gallery also enforces storage limits of up to 24 unpinned entries and approximately 200 MB per session.

## Running Tests

Run the full test suite from the project root:

```bash
python -m pytest -v
```

Alternatively, when your virtual environment is activated:

```bash
pytest -v
```

## Project Structure

```text
cartoon-me-main/
├── #1 - Start App (Mac).command
├── #1 - Start App (Mac-Linux Terminal).sh
├── #1 - Start App (Windows).bat
├── #2 - Clean & Reset (Mac).command
├── #2 - Clean & Reset (Windows).bat
├── .streamlit/
│   └── config.toml
├── assets/
│   └── Filter preview and banner images
├── filters/
│   ├── cartoon.py
│   ├── neonglow.py
│   ├── pixel.py
│   ├── pop_art.py
│   ├── registry.py
│   └── sketch.py
├── scripts/
│   └── Benchmark utilities
├── tests/
│   └── Unit, regression, and Gallery tests
├── utils/
│   └── Image processing, caching, and Gallery helpers
├── app.py
├── PRESENTATION_SCRIPT.md
├── pytest.ini
├── requirements.txt
└── .python-version
```

## How to Add a Filter

1. Create a new module in `filters/`, for example `filters/my_filter.py`.
2. Implement a filter function following this interface:

   ```python
   def apply_my_filter(image, intensity=50, **kwargs):
       ...
   ```

3. Follow these requirements:
   - Input: RGB `uint8` NumPy array with shape `(H, W, 3)`.
   - Do not modify the original input image.
   - Output: RGB `uint8` NumPy array with the same shape.
   - `intensity` ranges from `0` to `100`.
   - At intensity `0`, return an independent copy of the original image.
   - At intensity `100`, apply the strongest version of the effect.
   - Optional parameters should have defaults that reproduce the standard filter appearance.

4. Register the new filter in `FILTERS` inside `filters/registry.py`. Include its module, function, description, and optional parameter specifications.
5. Add unit tests in `tests/`, following the existing filter test conventions.

## Troubleshooting

- **Python version or wheel build errors:** Use Python 3.10–3.13, preferably Python 3.13. If necessary, remove `.venv` and run the appropriate launcher again.
- **Dependency installation fails:** Check your internet connection, update pip, and reinstall the requirements:

  ```bash
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  ```

- **Port already in use (8501):** Stop the existing Streamlit process or use another port:

  ```bash
  python -m streamlit run app.py --server.port 8502
  ```

- **Running `python app.py` directly fails:** Streamlit applications must be started using one of the provided launchers or:

  ```bash
  python -m streamlit run app.py
  ```