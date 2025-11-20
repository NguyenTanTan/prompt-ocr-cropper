# Examples

This directory contains example scripts demonstrating different document processing approaches.

## Scripts

### doctr_example.py
Simple example using Mindee's doctr library for OCR and text extraction.

**Usage:**
```bash
# Update the image_path in the script first
python examples/doctr_example.py
```

### a.py
Example using the deepdoctection library for document analysis.

**Note:** This requires the `deepdoctection` library which is not included in the main requirements.txt.

**Usage:**
```bash
pip install deepdoctection
# Update the image_path in the script first
python examples/a.py
```

### doclayout_yolo_demo.py
Demo using DocLayout-YOLO for document layout analysis and table detection.

**Note:** This requires additional dependencies:
```bash
pip install doclayout-yolo huggingface-hub opencv-python
```

**Usage:**
```bash
# Update image paths in the script first
python examples/doclayout_yolo_demo.py
```

## Archive

The `archive/` directory contains older versions of the main script for reference.

