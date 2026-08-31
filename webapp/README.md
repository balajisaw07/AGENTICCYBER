# Web Prototype

Full-stack web dashboard demonstrating the closed-loop system live.

## Structure

```
webapp/
├── backend/          ← FastAPI Python backend
└── frontend/         ← Vanilla HTML/CSS/JS frontend
```

## How to Run

```bash
# Install backend dependencies (from repo root)
pip install -r requirements.txt

# Start backend API
cd webapp/backend
uvicorn main:app --reload --port 8000

# Open frontend (in a new terminal or browser)
# Simply open webapp/frontend/index.html in your browser
# OR serve it:
cd webapp/frontend
python -m http.server 3000
# Then open http://localhost:3000
```

## API Documentation
FastAPI auto-generates OpenAPI docs at: http://localhost:8000/docs

## Four Dashboard Panels

1. **Attack Taxonomy Explorer** — Browse 40 GenAI attack vectors
2. **Live Simulation Feed** — Watch synthetic fraud being generated
3. **Detection Dashboard** — PR curve, confusion matrix, LLM explanations
4. **Adversarial Loop Chart** — The headline: F1/FPR improvement round-by-round

## Full documentation: [../docs/05_web_prototype.md](../docs/05_web_prototype.md)
