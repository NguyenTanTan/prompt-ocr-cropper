# Document Cropping with Mindee's doctr

This implementation uses [Mindee's doctr](https://github.com/mindee/doctr) library to extract text with character-level coordinates from documents, find areas matching a prompt, and crop the image area (optionally including nearby checkboxes).

## Features

1. **Text Extraction with Coordinates**: Uses doctr OCR to extract text with precise bounding box coordinates
2. **Prompt-based Matching**: Finds document areas that match a text prompt (exact, contains, or fuzzy matching)
3. **Smart Cropping**: Crops the matching area with configurable padding
4. **Checkbox Detection**: Optionally detects and includes nearby checkboxes in the crop

## Files

- `doctr_crop.py`: Full-featured script with command-line interface
- `doctr_example.py`: Simple example script demonstrating basic usage

## Installation

The script will automatically install `python-doctr[torch]` if not already installed. You also need:

```bash
pip install opencv-python pillow matplotlib numpy
```

## Usage

### Command-line Interface (`doctr_crop.py`)

```bash
python doctr_crop.py <image_path> <prompt> [options]
```

**Basic example:**
```bash
python doctr_crop.py test.png "easing" --show
```

**With checkbox detection:**
```bash
python doctr_crop.py test.png "easing" --include-checkbox --checkbox-radius 150 --output output/cropped.png
```

**Options:**
- `--output, -o`: Output path for cropped image
- `--padding, -p`: Padding around the cropped area (default: 20 pixels)
- `--include-checkbox`: Include nearby checkboxes in the crop
- `--checkbox-radius`: Radius to search for checkboxes (default: 100 pixels)
- `--match-mode`: Text matching mode - "exact", "contains", or "fuzzy" (default: "fuzzy")
- `--show`: Display the results with matplotlib

### Simple Example (`doctr_example.py`)

Edit the script to change:
- `image_path`: Path to your image
- `search_text`: Text to search for

Then run:
```bash
python doctr_example.py
```

## How It Works

1. **OCR Processing**: 
   - Loads the image and runs doctr OCR
   - Extracts words with bounding box coordinates
   - Converts normalized coordinates (0-1) to pixel coordinates

2. **Text Matching**:
   - Searches through extracted words for matches
   - Supports exact, contains, or fuzzy matching
   - Can match single words or multi-word phrases

3. **Cropping**:
   - Uses the bounding box of the matched text
   - Adds configurable padding
   - Optionally expands to include nearby checkboxes (detected using contour analysis)

4. **Checkbox Detection** (optional):
   - Searches in a radius around the matched text
   - Uses OpenCV contour detection to find checkbox-like shapes
   - Filters by size and aspect ratio

## Example Output

The script will:
- Print extracted text statistics
- Show matching results
- Display visualization (if `--show` is used)
- Save cropped image (if `--output` is specified)

## Notes

- The first matching area is used for cropping (you can modify the code to use the best match)
- Checkbox detection uses simple heuristics (size and aspect ratio) - may need tuning for your documents
- Normalized coordinates from doctr are automatically converted to pixel coordinates

