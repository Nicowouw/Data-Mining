# Full pipeline. Run from the project root. Total CPU time: roughly 2-3 hours (mostly GNN training).
set -e
python -m src.data
python -m src.features
python -m src.eda
python -m src.classic
python -W ignore -m src.gnn
python -m src.hybrid
python -W ignore -m src.stacking
python -W ignore -m src.drift
python -m src.shift
python -m src.leaderboard
python -W ignore -m src.explain
python -m streamlit run app/app.py
