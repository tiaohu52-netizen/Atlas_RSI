# Agent integrations

This directory is the portable delivery surface for external agents. It contains
the research and narration skills plus a stdio MCP configuration.

## MCP

Copy `mcp/atlas.json` into the MCP client configuration. Replace:

- `<ATLAS_TASK_ROOT>` with the task root you want the agent to use (for example
  `<ATLAS_WORK>/agent`);
- `atlas` with the absolute path to the packaged `atlas` / `atlas.exe` when the
  binary is not on `PATH`.

The server speaks the MCP stdio transport. Keep the process local; it exposes
the same task root, tools, and evidence as the CLI.

## Skills

Install the repository copies into the skill directory used by your agent:

```sh
python -B scripts/install_agent_skills.py --target <agent-skills-directory>
```

Use `--force` to update an existing installation. The skills deliberately avoid
absolute checkout paths and hard-coded capability counts; discover live counts
with `atlas agent coverage --json`.

## Narration

`skills/atlas-narrate/SKILL.md` is the contract between an external agent and
the Atlas desktop. The agent submits a card with:

```sh
atlas agent narrate <card.json> --evidence <receipt-or-artifact> --json
```

The host validates the card and hashes the evidence bytes itself. Only a
matching digest marks the card `verified` in the desktop timeline; a card
without evidence stays visibly unverified.