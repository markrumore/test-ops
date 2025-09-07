#!/bin/bash

# Specify the name of the Jupyter notebook (without the file extension)
NOTEBOOK_NAME="your_notebook_name"

# Convert the notebook to a Python script
jupyter nbconvert --to script "${NOTEBOOK_NAME}.ipynb" --output "${NOTEBOOK_NAME}.py"

# Optional: Clean up the generated files (remove intermediate files)
# rm "${NOTEBOOK_NAME}.html"
# rm "${NOTEBOOK_NAME}.py"


