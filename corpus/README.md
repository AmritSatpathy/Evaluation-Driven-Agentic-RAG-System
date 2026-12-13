# Initial upstream corpus

The `m1-v1` manifest contains two pages each from FastAPI 0.115.12, PostgreSQL 17 and Kubernetes 1.34. FastAPI uses a release tag, Kubernetes a pinned repository commit, and PostgreSQL the official major-version HTML manuals. FastAPI and Kubernetes pin raw bytes. PostgreSQL pins a canonical digest of the extracted title, sections, offsets and code spans because live responses can differ in their site asset URLs. The catalog records both raw and normalized SHA-256 for all six sources. Keep the verified files in private local storage and use offline snapshot replay for raw-byte reproducibility. If the pinned content changes, publish a new corpus version and preserve earlier experiment manifests.

FastAPI uses the MIT license, PostgreSQL publishes the PostgreSQL License, and the Kubernetes website documentation uses CC BY 4.0. The manifest keeps the source and license links for attribution. Upstream document bytes and SQLite artifacts stay outside Git. Fixture content under `tests/fixtures/` is synthetic and intended for software tests. [FastAPI license](https://raw.githubusercontent.com/fastapi/fastapi/0.115.12/LICENSE), [PostgreSQL license](https://www.postgresql.org/about/licence/), [Kubernetes website license](https://github.com/kubernetes/website/blob/47132eb5367cfdcba0a3b33a0b3ffc81185bd7e8/LICENSE).

See [QUICKSTART.md](../QUICKSTART.md) for download, replay and inspection commands.

`dense-smoke-queries.json` contains unlabelled queries for the exact/HNSW comparison. `retrieval-development-v1.json` is a small authored development fixture with 15 questions and relevant manifest filenames, including three questions that require two documents. The CLI resolves those filenames to source/version document IDs and passes only the questions to retrieval. Keep evaluation fixtures out of the indexed corpus. See the [benchmark protocol](../EVALUATION.md).

`reranking-development-v1.json` contains ten development questions with short supporting passage anchors from the versioned sources. The reranking benchmark uses those anchors to check retrieved chunk IDs and sends only questions and retrieved passages to the reranker. Several topics overlap with M3 development questions, so both fixtures belong to development.

`adaptive-retrieval-development-v1.json` contains six authored retrieval cases for M6, including a Kubernetes bridge from Deployment to Service. Each support item identifies a manifest filename and an exact passage anchor. The benchmark resolves anchors independently of the retrieved context. The cases share source topics with earlier development fixtures.

`grounding-validation-v1.json` holds 12 synthetic text/evidence pairs for the M8 lexical gates. The pairs are labelled by metric and polarity for validation. Keep these labels and questions outside the indexed corpus and future held-out benchmarks. [Threshold selection](../docs/decisions/0008-claim-evidence-verification.md).
