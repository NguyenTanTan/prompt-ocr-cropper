# Project Structure

```
crop-image/
├── doctr_crop.py          # Main script - document cropping tool
├── requirements.txt       # Python dependencies
├── README.md             # Main documentation
├── .gitignore            # Git ignore rules
│
├── input/                # Sample and test images
│   ├── test.png          # Sample test image
│   ├── test2.png         # Sample test image
│   └── test3.png         # Sample test image
│
├── examples/             # Example scripts and demos
│   ├── README.md         # Examples documentation
│   ├── doctr_example.py  # Simple doctr usage example
│   ├── a.py              # Deepdoctection example
│   ├── doclayout_yolo_demo.py  # YOLO layout detection demo
│   └── archive/          # Old versions of scripts
│       ├── doctr_cropv1.py
│       └── doctr_cropv2.py
│
├── docs/                 # Additional documentation
│   ├── PROJECT_STRUCTURE.md  # This file
│   └── README_DOCTR.md   # Original doctr documentation
│
└── output/               # Output directory (gitignored)
    └── ...               # Generated cropped images and results
```

## Main Script

- **doctr_crop.py**: The main document cropping tool with full CLI support. This is the primary script to use.

## Input

The `input/` directory contains sample and test images:
- Sample document images for testing
- Example images for demonstrations
- Test images for development

## Examples

All example scripts are in the `examples/` directory. Note that these scripts may reference image paths that need to be updated:

- **doctr_example.py**: Simple example showing basic doctr OCR usage
- **a.py**: Example using deepdoctection library (different from main tool)
- **doclayout_yolo_demo.py**: YOLO-based layout detection demo

To run examples, update the image paths in the scripts and run from the project root:

```bash
python examples/doctr_example.py
```

## Output

The `output/` directory is gitignored and contains generated files like:
- Cropped images
- OCR visualizations
- Detection results

