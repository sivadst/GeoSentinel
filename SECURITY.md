# Security Policy

## Reporting a Vulnerability
Please do not report security vulnerabilities through public GitHub issues. Instead, report them directly to the maintainers.

## Audit Logs
A dependency audit via `pip-audit` was conducted. Minor vulnerabilities in base pip environment noted and accepted as they are out of the application scope directly.
All credentials (ACLED, etc) are strictly managed via `.env` files which are git-ignored.
No secrets are embedded in code or notebooks.
Endpoints are heavily typed using Pydantic, preventing injection.
