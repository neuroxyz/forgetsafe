# MCP server

The MCP server gives any MCP client, including Claude Code and Codex, a long-term memory with deletion that reaches everything
built from a memory. It runs locally over stdio.

```bash
pip install "forgetsafe[mcp]"
```

## Tools

| Tool | What it does | Changes data |
|---|---|---|
| `remember` | Stores a message and extracts the facts in it | yes |
| `end_session` | Builds the session summary and updates the profile | yes |
| `recall` | Searches memory; returns ranked matches with their item ids and source ids | no |
| `plan_forget` | Shows what forgetting would remove. Nothing is deleted | writes a plan record only |
| `confirm_forget` | Deletes what a plan listed, then verifies it | **deletes** |
| `get_certificate` | Returns the signed deletion certificate and whether its signature is valid | no |

Forgetting takes two calls on purpose. `plan_forget` accepts item ids, a session, a person or topic, a plain-language description,
or everything. The agent shows the plan to you, and `confirm_forget` runs only after you agree. `confirm_forget` is marked destructive,
so clients that ask before running such a tool will ask. **Do not put `confirm_forget` on an auto-approve list.**

Plans and certificates carry ids, kinds and counts. They never contain the forgotten text.

## Connect Claude Code

```bash
claude mcp add forgetsafe -e FORGETSAFE_USER=you -- forgetsafe-mcp
claude mcp list          # should show forgetsafe as connected
```

## Connect Codex

```bash
codex mcp add forgetsafe --env FORGETSAFE_USER=you -- forgetsafe-mcp
```

or in `~/.codex/config.toml`:

```toml
[mcp_servers.forgetsafe]
command = "forgetsafe-mcp"

[mcp_servers.forgetsafe.env]
FORGETSAFE_USER = "you"
```

The Codex syntax is from [OpenAI's MCP documentation](https://developers.openai.com/codex/mcp). It was not run here, because Codex is not
installed on the machine used for testing.

## Settings

| Variable | Purpose | Default |
|---|---|---|
| `FORGETSAFE_HOME` | where data is stored | `~/.forgetsafe` |
| `FORGETSAFE_USER` | the user id when a tool call gives none | `default` |
| `FORGETSAFE_TENANT` | tenant id | `default` |
| `FORGETSAFE_SESSION` | session id for `remember` | `default` |
| `FORGETSAFE_LLM_BASE_URL`, `FORGETSAFE_LLM_MODEL` | an OpenAI-compatible model for extraction and checks | offline test model |
| `FORGETSAFE_EMBEDDER` | `fake` or `st` (a real embedder) | `fake` |
| `FORGETSAFE_SIGNING_KEY` | certificate signing key | generated and stored in the database |

**With the offline default model, only first-person sentences ("I live in Dhaka") become facts.** Point `FORGETSAFE_LLM_BASE_URL` at a real
model, and set `FORGETSAFE_EMBEDDER=st`, for general text and meaningful search. See [Installation](installation.md).

## What a session looks like

This is a real Claude Code session against the server (Claude Code 2.1.334, offline test model), condensed:

1. *remember* "I adore Zebramark the pet. I live in Dhaka." stored one message and extracted two facts.
2. *recall* "Zebramark" returned both facts.
3. *plan_forget* with those ids added the original message, because forgetting only the facts would have left the text in the store.
   The plan listed 8 items.
4. After the user approved, *confirm_forget* removed 2 facts, 1 message, 2 embeddings, 1 cache entry and 2 index entries.
5. The certificate was `VERIFIED` with a valid signature, and a byte search of the data directory found no trace of the word.

The same session also showed a mistake to avoid: `recall` returns ranked matches, not filtered ones, so the agent passed an unrelated fact
(Dhaka) to the plan and it was deleted too. Show the plan to the person, and pass `plan_forget` only the memories they meant.

## Limits

* **The conversation itself is outside ForgetSafe.** Text returned by `recall` enters the chat with your model provider. ForgetSafe deletes its own stores,
  but it cannot remove that text from the client's saved session transcript (Claude Code keeps one on disk) or from the provider's logs.
* **It does not manage the client's own memory files.** Claude Code's `CLAUDE.md` and memory notes, and Codex's `AGENTS.md`, are plain files that this
  server never sees.
* Only what is stored through `remember` is tracked. Local use only: there is no remote transport or authentication, so run it per user, over stdio.
* Backups of the data directory are not touched. See [Backups](backups.md).
