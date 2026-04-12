# Contributing

Thanks for contributing to this project.

## Local Setup

1. Clone the repository.
2. Create a virtual environment.
3. Install dependencies with `pip install -r requirements.txt`.
4. Copy `.env.example` to `.env` if you want to use environment variables locally.
5. Run the app with `streamlit run app.py`.

## Development Notes

- Keep secrets in `.env`, Streamlit secrets, or your deployment platform settings.
- Do not commit generated artifacts, model caches, or local virtual environments.
- When you change the product flow or setup instructions, update `README.md` in the same pull request.
- Prefer small, focused commits that are easy to review.

## Basic Checks

Run this quick validation before opening a pull request:

```bash
python -m py_compile app.py backend.py ui.py
```

If you changed dependencies, update `requirements.txt` and mention the reason in your pull request.
