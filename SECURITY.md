# Security Policy

## Supported Versions

The latest public release and the default branch are supported for security fixes.

Current first public release:

```text
v1.0.0
```

## Reporting A Vulnerability

Preferred channels:

1. GitHub Security Advisories  
   Use the repository Security tab when available:
   `https://github.com/qianchuyan409019/search-space-diagnostics-studio/security/advisories/new`

2. GitHub Issues  
   For non-sensitive security hardening suggestions:
   `https://github.com/qianchuyan409019/search-space-diagnostics-studio/issues`

3. GitHub Discussions  
   Optional for general questions and usage guidance:
   `https://github.com/qianchuyan409019/search-space-diagnostics-studio/discussions`

Email is intentionally not the primary reporting channel. Please avoid posting private datasets, credentials, or sensitive logs in public issues.

## Important Security Notes

Search Space Diagnostics Studio is local-first, but it intentionally supports:

- custom objective functions
- Python plugins
- Jinja2 report templates

These execute local code. Only run trusted code. Review plugins before enabling them.

The application should not:

- execute untrusted code remotely
- delete user files automatically
- require credentials
- send private datasets to external services
