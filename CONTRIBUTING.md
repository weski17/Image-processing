# Contributing

The goal is a repository that stays runnable and only claims what its code and reports show.

## 1. Commits: Conventional Commits

```
<type>(<optional scope>): <short description in the imperative>

<optional: what and why, in full sentences>
```

| Type | When |
|---|---|
| `feat` | new function or script |
| `fix` | bug fix (say **what** was wrong) |
| `docs` | documentation only |
| `refactor` | restructuring without behaviour change |
| `style` | formatting and naming, no change in logic |
| `ci` | GitHub Actions |
| `chore` | tooling, dependencies, configuration, cleanup |

One commit is one logical change. Write the description in English, without a final period.

## 2. Code

- One folder per lab; each script stays runnable on its own.
- Scripts load images by file name and are started from inside their folder.
- Names, docstrings, comments and UI strings are in English. Comments explain *why*.
- Every function has a docstring and type hints.

## 3. Tests and figures

- A bug fix comes with a test in `tests/` that fails without it.
- Compare with OpenCV or with a synthetic image whose result is known. Tests run without a display.
- If the output changes, run `python tools/make_figures.py` and commit the new figures.
- The lab reports document the state at submission time and are not edited.

## 4. What does not belong in the repository

- IDE folders, virtual environments and caches
- Credentials, personal photos and images whose licence does not allow redistribution

## 5. Before every push

- [ ] `python -m unittest discover -s tests` passes
- [ ] the changed script has been run
- [ ] the README is up to date
- [ ] no secrets or personal data in the diff

CI runs the syntax check and the tests with NumPy 1.26 and 2.0 on every push to `main` and on pull
requests.
