# SpotCheck AI — Quick-Reference Commands

# 1. Run the full core pipeline (Steps 1 -> 4: check -> train -> eval -> predict)
.venv/bin/python main.py all

# 2. Or run individual core stages:
.venv/bin/python main.py check
.venv/bin/python main.py train --epochs 15 --patience 6
.venv/bin/python main.py eval --lesion-threshold 0.35
.venv/bin/python main.py predict --source data/test --lesion-threshold 0.35

# 3. Run the 3-Research-Question Suite (RQ1: 5-Fold CV, RQ2: Domain Bias, RQ3: Threshold/ECE)
.venv/bin/python main.py research --folds 5 --cv-epochs 6 --rq2-epochs 10

# Or run individual Research Questions:
.venv/bin/python main.py rq1 --folds 5 --epochs 6
.venv/bin/python main.py rq2 --epochs 10
.venv/bin/python main.py rq3

# 4. Launch the interactive Gradio demo in Safety-First mode (http://127.0.0.1:7860):
.venv/bin/python main.py demo --lesion-threshold 0.35
