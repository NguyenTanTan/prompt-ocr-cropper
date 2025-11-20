# Contributing

Thank you for your interest in contributing to this project!

## Development Setup

1. Fork the repository
2. Clone your fork:
   ```bash
   git clone <your-fork-url>
   cd crop-image
   ```

3. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Code Style

- Follow PEP 8 style guidelines
- Use type hints where appropriate
- Add docstrings to functions and classes
- Keep functions focused and modular

## Testing

Before submitting a pull request:
- Test your changes with various image types
- Ensure the main script (`doctr_crop.py`) works correctly
- Update documentation if you add new features

## Submitting Changes

1. Create a new branch for your changes
2. Make your changes
3. Test thoroughly
4. Update documentation if needed
5. Submit a pull request with a clear description

## Project Structure

- Main script: `doctr_crop.py` (keep at root)
- Examples: `examples/` directory
- Documentation: `docs/` directory
- Output files: `output/` (gitignored)

