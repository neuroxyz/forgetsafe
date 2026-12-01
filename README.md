# ForgetSafe

ForgetSafe is a work-in-progress Python library that adds lineage-complete deletion to AI agent memory: when a user asks an agent to forget something, it removes the raw conversation turns and everything derived from them (facts, summaries, profiles, embeddings, vector index entries, caches), regenerates mixed summaries from the remaining sources, and produces a verifiable deletion certificate.
