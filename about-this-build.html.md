# About this build

This documentation was built on **2026-12-14 20:47 UTC** from commit 1df4199 on branch main, for **kodokan 0.0.44** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 1df4199e200b9494dfde6a2a7b72421832bc5c4b |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/kodokan    |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/kodokan                                                            |
| Run          | 49388689490                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 1df4199e200b9494dfde6a2a7b72421832bc5c4b (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.26  |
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

Latest release: 0.0.44, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/kodokan && cd kodokan
git checkout 1df4199e200b9494dfde6a2a7b72421832bc5c4b
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
