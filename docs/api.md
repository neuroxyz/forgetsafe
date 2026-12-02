# API reference

Generated from the docstrings. The REST API has its own interactive reference at `/docs` on a running server.

## Entry points

::: forgetsafe
    options:
      members:
        - forget
        - confirm
        - resume
        - verify
        - escalate
        - verify_certificate
        - ForgetRequest
        - MemoryGraph
        - recheck
        - recheck_pending
        - register_backup
        - list_backups
        - retire_backup
        - Backup

## Backups

::: forgetsafe.backups

## Memory and pipeline

::: forgetsafe.pipeline.memory
::: forgetsafe.pipeline.llm
::: forgetsafe.pipeline.embedder

## Lineage

::: forgetsafe.lineage.model
::: forgetsafe.lineage.graph
::: forgetsafe.lineage.capture

## Forgetting

::: forgetsafe.forget.resolve
::: forgetsafe.forget.plan
::: forgetsafe.forget.execute
::: forgetsafe.forget.rederive

## Verification

::: forgetsafe.verify.certificate
::: forgetsafe.verify.run
::: forgetsafe.verify.structural
::: forgetsafe.verify.content
::: forgetsafe.verify.behavioural

## Stores

::: forgetsafe.stores.base
::: forgetsafe.stores.sqlite
::: forgetsafe.stores.vector.numpy
::: forgetsafe.stores.vector.faiss
::: forgetsafe.stores.vector.chroma
::: forgetsafe.stores.vector.qdrant
::: forgetsafe.stores.vector.pgvector
