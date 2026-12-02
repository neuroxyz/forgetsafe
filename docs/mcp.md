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

Plans and certificates carry ids, kinds and counts, and certificates never contain the forgotten text. A plan can also list other memories it would remove
along with the one you asked about (`also_removed`, with a short preview), so you can approve it knowingly.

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

This is a real Claude Code session against the server (offline test model), condensed:

1. *remember* "I adore Zebramark the pet. I live in Dhaka." stored one message and extracted two facts.
2. *recall* "Zebramark" returned both facts, one of them a weak, unrelated match.
3. *plan_forget* with only the Zebramark fact planned to remove the fact, its embedding, a cache entry and an index entry, and to cut the sentence
   "I adore Zebramark the pet." out of the original message. `also_removed` was empty, because "I live in Dhaka." stays in the message.
4. After the user approved, *confirm_forget* ran it. The certificate was `VERIFIED` with a valid signature.
5. A byte search of the data directory found no trace of the word. "Dhaka" was still recalled and still stored.

If a fact is not worded the same way in its message, the sentence cannot be cut out and the whole message goes. The plan then lists the other facts lost with it in
`also_removed`. Show that list to the person before confirming. Pass `include_sources=false` only to forget a fact on its own: it leaves the information in the message,
so verification fails.

Pass `plan_forget` only the memories the person meant. `recall` returns ranked matches, not filtered ones, and a weak match passed to the plan is deleted.

## Limits

* **The conversation itself is outside ForgetSafe.** Text returned by `recall` enters the chat with your model provider. ForgetSafe deletes its own stores,
  but it cannot remove that text from the client's saved session transcript (Claude Code keeps one on disk) or from the provider's logs.
* **It does not manage the client's own memory files.** Claude Code's `CLAUDE.md` and memory notes, and Codex's `AGENTS.md`, are plain files that this
  server never sees.
* Only what is stored through `remember` is tracked. Local use only: there is no remote transport or authentication, so run it per user, over stdio.
* Backups of the data directory are not touched. See [Backups](backups.md).
