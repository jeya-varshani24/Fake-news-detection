# Fake News Detection — Quick Start

1. Create venv:
   python -m venv venv
   source venv/bin/activate  # or venv\Scripts\activate on Windows

2. Install:
   pip install -r requirements.txt

3. Put dataset at data/fake_or_real_news.csv with columns: title (optional), text, label

4. Train:
   python src/train_model.py

5. Run:
   python app.py

Visit http://127.0.0.1:5000/
