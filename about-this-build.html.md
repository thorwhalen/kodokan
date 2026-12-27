# About this build

This documentation was built on **2026-12-27 12:42 UTC** from commit 3759d94 on branch main, for **kodokan 0.0.47** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 3759d9477fb590fe95db6188e28e586921edc639 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/kodokan    |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/kodokan                                                            |
| Run          | 52109947814                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 3759d9477fb590fe95db6188e28e586921edc639 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme pydata_sphinx_theme) |
| accent        | #005b9c                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.0.47, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/kodokan && cd kodokan
git checkout 3759d9477fb590fe95db6188e28e586921edc639
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
