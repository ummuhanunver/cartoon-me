# Cartoon Me! – Creative Photo Filter Studio

## About the Project

Cartoon Me! is a creative photo editing web application that transforms ordinary photographs into artistic images using different visual filters.

Users can upload their photos, select a filter, adjust its intensity, preview the results, and download their transformed artwork.

## Features

- Upload images in JPG, JPEG, and PNG formats.
- Apply five different artistic filters:
  - Cartoon
  - Pencil Sketch
  - Pixel Art
  - Neon Glow
  - Pop Art
- Adjust filter intensity.
- Preview original and processed images.
- Download transformed images.
- Save created artworks in a session gallery.

## Technologies Used

- Python
- Streamlit
- OpenCV
- NumPy
- Pillow
- Git and GitHub

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/ummuhanunver/cartoon-me
   ```

2. Navigate to the project directory:

   ```bash
   cd cartoon-me
   ```

3. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

4. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Run the application:

   ```bash
   streamlit run app.py
   ```

## Project Structure

```text
cartoon-me/
├── assets/
├── filters/
├── tests/
├── utils/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Usage

1. Launch the application.
2. Upload an image.
3. Select one of the available filters.
4. Adjust the filter intensity.
5. Apply the filter.
6. Preview and download your artwork.

