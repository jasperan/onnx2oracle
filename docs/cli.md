# Command line

Commands that talk to a database take `--dsn` or `--target local`. Without either they use `ORACLE_DSN`, then
`~/.onnx2oracle/config.toml`, then the local Docker database.

Every command exits with 0 on success, 1 when something failed, and 2 when it was called incorrectly. `presets`, `list`,
`embed` and `rerank` print JSON with `--json`.

<!-- generated:cli -->

## onnx2oracle presets

List the models that are tested against a real database.

|Option|Meaning|
|---|---|
|`--json`|Print a JSON array.|

## onnx2oracle inspect

Show what onnx2oracle detects about a model, without building or loading it.

|Option|Meaning|
|---|---|
|`MODEL`|A preset (see `presets`) or any HuggingFace repository, e.g. BAAI/bge-base-en-v1.5.|
|`--revision`|HuggingFace branch, tag or commit. Default: the preset's pinned commit, else main.|
|`--cache-dir`|HuggingFace download cache.|

## onnx2oracle load

Build a model and register it in the database.

|Option|Meaning|
|---|---|
|`MODEL`|A preset (see `presets`) or any HuggingFace repository, e.g. BAAI/bge-base-en-v1.5.|
|`--name`|Model name in Oracle. Default: derived from the repository name.|
|`--precision`|fp32 (exact) or int8 (about a quarter of the size, faster).|
|`--share-weights`, `--no-share-weights`|Keep one copy of the weights in shared memory instead of one per session (23.26.1+). Default: as the model being replaced, otherwise off.|
|`--directory`|Database DIRECTORY that --share-weights passes files through; they are removed afterwards.|
|`--force`|Replace a model that is already registered.|
|`--revision`|HuggingFace branch, tag or commit. Default: the preset's pinned commit, else main.|
|`--task`|embedding or reranker. Default: detected.|
|`--pooling`|mean or cls. Default: detected.|
|`--normalize`, `--no-normalize`|L2-normalize. Default: detected.|
|`--max-length`|Truncate after this many tokens. Default: detected.|
|`--target`|'local' for the Docker database. Wins over ORACLE_DSN and config.toml.|
|`--dsn`|user/password@host:port/service, or user/password@tns_alias.|
|`--cache-dir`|HuggingFace download cache.|
|`--no-cache`|Rebuild even if this exact graph was built before.|

## onnx2oracle export

Write the ONNX file instead of loading it, for a DBA to load from a database directory.

|Option|Meaning|
|---|---|
|`MODEL`|A preset (see `presets`) or any HuggingFace repository, e.g. BAAI/bge-base-en-v1.5.|
|`--output`, `-o`|File to write, e.g. minilm.onnx.|
|`--precision`|fp32 (exact) or int8 (about a quarter of the size, faster).|
|`--compat`|Build for databases older than 23.26.3.|
|`--revision`|HuggingFace branch, tag or commit. Default: the preset's pinned commit, else main.|
|`--name`|Model name in Oracle. Default: derived from the repository name.|
|`--task`|embedding or reranker. Default: detected.|
|`--pooling`|mean or cls. Default: detected.|
|`--normalize`, `--no-normalize`|L2-normalize. Default: detected.|
|`--max-length`|Truncate after this many tokens. Default: detected.|
|`--cache-dir`|HuggingFace download cache.|
|`--no-cache`|Rebuild even if this exact graph was built before.|

## onnx2oracle list

List the ONNX models registered in the database and where they came from.

|Option|Meaning|
|---|---|
|`--json`|Print a JSON array.|
|`--target`|'local' for the Docker database. Wins over ORACLE_DSN and config.toml.|
|`--dsn`|user/password@host:port/service, or user/password@tns_alias.|

## onnx2oracle drop

Remove a model from the database.

|Option|Meaning|
|---|---|
|`NAME`|Name of a registered model.|
|`--target`|'local' for the Docker database. Wins over ORACLE_DSN and config.toml.|
|`--dsn`|user/password@host:port/service, or user/password@tns_alias.|

## onnx2oracle verify

Prove that registered models give the same answers as the originals on HuggingFace.

|Option|Meaning|
|---|---|
|`--name`|Model to verify. Default: all that onnx2oracle loaded.|
|`--target`|'local' for the Docker database. Wins over ORACLE_DSN and config.toml.|
|`--dsn`|user/password@host:port/service, or user/password@tns_alias.|
|`--cache-dir`|HuggingFace download cache.|

## onnx2oracle embed

Embed text with a registered model.

|Option|Meaning|
|---|---|
|`TEXTS`|One or more texts; all are embedded in a single query.|
|`--name`|Registered model. Default: the only one of its kind.|
|`--json`|Print a JSON array of {text, dims, norm, embedding}.|
|`--target`|'local' for the Docker database. Wins over ORACLE_DSN and config.toml.|
|`--dsn`|user/password@host:port/service, or user/password@tns_alias.|

## onnx2oracle rerank

Rank documents by relevance to a query with a registered reranker.

|Option|Meaning|
|---|---|
|`--query`, `-q`|What the reader is looking for.|
|`--doc`, `-d`|A document to score; repeat for more.|
|`--name`|Registered model. Default: the only one of its kind.|
|`--json`|Print a JSON array of {document, score}, best first.|
|`--target`|'local' for the Docker database. Wins over ORACLE_DSN and config.toml.|
|`--dsn`|user/password@host:port/service, or user/password@tns_alias.|

## onnx2oracle preflight

Check that the database can load ONNX models, and with which features.

|Option|Meaning|
|---|---|
|`--target`|'local' for the Docker database. Wins over ORACLE_DSN and config.toml.|
|`--dsn`|user/password@host:port/service, or user/password@tns_alias.|

## onnx2oracle version

Print the installed version.

## onnx2oracle docker up

Start the Oracle AI Database Free container.

|Option|Meaning|
|---|---|
|`--wait`, `--no-wait`|Wait for a SQL readiness probe to pass.|
|`--wait-timeout`|Seconds to wait before failing the SQL readiness probe.|
|`--wait-interval`|Seconds between SQL readiness probes.|

## onnx2oracle docker down

Stop the Oracle container.

|Option|Meaning|
|---|---|
|`--volumes`, `-v`|Remove the database volume too.|

## onnx2oracle docker logs

Tail Oracle container logs.

|Option|Meaning|
|---|---|
|`-f`, `--follow`||

## onnx2oracle config show

Print the config file's contents (passwords and tokens masked, comments omitted).

## onnx2oracle config set

Set a key in ~/.onnx2oracle/config.toml (file mode 0600).

|Option|Meaning|
|---|---|
|`KV`|key=value (stored in the [default] table)|

<!-- /generated -->

## Environment variables

|Variable|Purpose|Default|
|---|---|---|
|`ORACLE_DSN`|`user/password@host:port/service`||
|`ORACLE_PWD`|Password of the local Docker database|`onnx2oracle`|
|`ORACLE_PORT`|Its port on this machine|`1521`|
|`ORACLE_IMAGE`|Its image|`container-registry.oracle.com/database/free:latest`|
|`ONNX2ORACLE_CACHE_DIR`|Where built graphs are kept|`~/.onnx2oracle/cache`|
|`TNS_ADMIN`|Directory with `tnsnames.ora`, or an unzipped wallet||
|`ORACLE_WALLET_PASSWORD`|Password of that wallet||
|`HF_TOKEN`|HuggingFace token, for gated models||
|`HF_HOME`|HuggingFace download cache|`~/.cache/huggingface`|
