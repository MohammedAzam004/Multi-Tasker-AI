# Security

## Secrets

- Never commit `.env`, `.streamlit/secrets.toml`, API keys, access tokens, or private credentials.
- Use `.env.example` as the public template for required environment variables.
- For production deployments, store secrets in your hosting platform's secret manager instead of hardcoding them in code or markdown files.

## If a Secret Is Exposed

1. Revoke or rotate the exposed key immediately.
2. Remove the secret from the codebase and configuration files.
3. Confirm the secret is not staged with `git status` and `git diff --cached`.
4. If it was committed earlier, rewrite history before pushing or rotate the credential and treat it as compromised.

## Deployment Hygiene

- Keep debug logging off in production unless you need it for troubleshooting.
- Review uploaded-file handling and external API usage before exposing the app publicly.
- Validate `.gitignore` changes whenever new local config files or model artifacts are introduced.
