# For AI agents

`kodokan` ships artifacts for coding agents alongside its code. This page lists
them, says where each lives in the repository, and points at the
machine-readable copies of this documentation.

## Skills

Skills are folders holding a `SKILL.md` (the [Agent Skills](https://agentskills.io) format): a description that tells an agent when to use it and a body with the procedure. Install one into your agent with `gh skill` (any host: `--agent claude-code`, `copilot`, `cursor`, `codex`, `gemini`), or use the copy bundled in the wheel.

### `kodokan-competitions`

Refresh the calendar of upcoming youth judo competitions in a French département (by default the Bouches-du-Rhône, around Aix-en-Provence) and say, for each, who may enter: open to any licensed judoka, by qualification, a friendly (amical) interclub limited to named clubs, or by invitation, judged against the user’s home club. Publishes the result to the Resources page of judo.thorwhalen.com. Use when asked to “refresh/update the competition calendar”, “which competitions can we go to”, “what judo competitions are coming up in Aix / the 13 / Bouches-du-Rhône”, “is this tournament open to our club”, “add this interclub to the calendar”, or when the calendar on the site looks stale.

Source: [`.claude/skills/kodokan-competitions`](https://github.com/thorwhalen/kodokan/tree/HEAD/.claude/skills/kodokan-competitions).

## Machine-readable documentation

This site publishes the same documentation in forms that fit an agent’s context window:

- [`llms.txt`](https://thorwhalen.github.io/kodokan/llms.txt): an index of every page with a one-line description ([llms.txt](https://llmstxt.org) format)
- [`kodokan.md`](https://thorwhalen.github.io/kodokan/kodokan.md): the whole documentation as one Markdown file
- `<page>.html.md`: a rendered Markdown twin of every page, advertised from each page’s `<head>` with `<link rel="alternate" type="text/markdown">`
- [`objects.inv`](https://thorwhalen.github.io/kodokan/objects.inv): the Sphinx inventory: a symbol-to-URL index (`sphobjinv convert plain objects.inv -`)
