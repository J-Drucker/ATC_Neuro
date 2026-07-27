# Harmonize

Utilities for loading and harmonizing ATC research data.

## Install for development

From this directory:

```bash
python -m pip install -e ".[dev]"
```

## Use

```python
from harmonize import load_ufa

data = load_ufa("data/UFA_Data/example.json")
```

## Configuration editor

Launch the CSV configuration editor after installing the package:

```bash
harmonize-gui
```

Configuration files are loaded from and saved to the `configs` directory by
default. Double-click a table cell to edit it.
