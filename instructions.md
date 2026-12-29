# Run the full pipeline (Steps 1 -> 4; also default when clicking Run in PyCharm)
.venv/bin/python main.py all

# Or run individual stages:
.venv/bin/python main.py check
.venv/bin/python main.py train --epochs 20 --patience 8
.venv/bin/python main.py eval
.venv/bin/python main.py predict --source data/test

# Launch the interactive web demo in your browser (http://127.0.0.1:7860):
.venv/bin/python main.py demo
