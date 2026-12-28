# Running in production

## Privileges

A schema needs one privilege beyond the usual developer role:

```sql
GRANT CREATE MINING MODEL TO app_user;
```

`onnx2oracle preflight` checks by loading a tiny model as that user. To let another schema use a model without owning a
copy:

```sql
GRANT SELECT ON MINING MODEL app_user.ALL_MINILM_L6_V2 TO reporting_user;
```

## One copy of the weights

By default each database session loads its own copy of a model into private memory on first use. With a connection pool,
that adds up:

<!-- generated:memory -->

|`all-MiniLM-L6-v2`|Memory per session|
|---|--:|
|Default|140.6 MB|
|`--share-weights`|0.5 MB|

<!-- /generated -->

```bash
onnx2oracle load all-MiniLM-L6-v2 --share-weights
```

`--share-weights` stores the tensors outside the graph and enables
[`INMEMORY_ONNX_MODEL`](https://docs.oracle.com/en/database/oracle/oracle-database/26/vecse/inmemory_onnx_model-dbms_vector.html),
which keeps one copy in shared memory. It needs 23.26.1 or later. Oracle reads such models from files on the database
server; onnx2oracle writes those files over your SQL connection and removes them afterwards, so you do not need access to
the server. You do need a directory:

```sql
GRANT READ, WRITE ON DIRECTORY DATA_PUMP_DIR TO app_user;
```

The space for shared weights is a fraction of `PGA_AGGREGATE_LIMIT`. Oracle AI Database Free has room for about two small
models. When it is full the model still loads and works, without sharing, and the command says so.

## Replacing a model

```bash
onnx2oracle load bge-small-en-v1.5 --name SEARCH_MODEL --force
```

`--force` loads the new model under a temporary name and swaps it in once Oracle has accepted it. Grants and weight sharing
carry over. If anything fails, the old model keeps serving or is put back.

The swap is two renames. A query that starts between them fails with `ORA-40284`, so retry it or replace models in a quiet
moment. Vectors from different models are not comparable, so re-embed your columns in the same deployment.

## Upgrading from 0.1

Models loaded with 0.1 stay as they are, and `verify` skips them because they do not say where they came from. Their
vectors differ from the original model's for accented text, and for all text with `all-mpnet-base-v2`. Load each model
again, then embed every row again:

```bash
onnx2oracle load all-MiniLM-L6-v2 --force
```

```sql
UPDATE articles SET embedding = VECTOR_EMBEDDING(ALL_MINILM_L6_V2 USING body AS DATA);
```

A query that is embedded with the new model does not match rows that were embedded with the old one, so do both in the
same maintenance window. If the table has a neighbor partition index, rebuild it afterwards: its partitions were computed
from the old vectors.

## Knowing what is deployed

```bash
onnx2oracle list
```

```text
Name                     Task        Size  Precision  Weights      Source
ALL_MINILM_L6_V2         embedding  92 MB  fp32       per session  sentence-transformers/all-MiniLM-L6-v2@1110a24
MS_MARCO_MINILM_L_6_V2   reranker   93 MB  fp32       per session  cross-encoder/ms-marco-MiniLM-L6-v2@233902d
```

The repository, commit and settings are stored in the database with the model. Presets are pinned to a commit. For
other models, pin one yourself with `--revision`.

`onnx2oracle verify --name ...` exits with an error if the model no longer matches its source, so it can run in CI or
after a database upgrade.

## Databases you cannot reach

Where only a DBA may connect, write a file instead:

```bash
onnx2oracle export bge-small-en-v1.5 -o bge.onnx
```

The command prints the `DBMS_VECTOR.LOAD_ONNX_MODEL` call to run on the other side. Add `--compat` for databases older
than 23.26.3.

## Autonomous Database

By default it accepts only connections with a wallet. Download the wallet from the console, unzip it, and use a name from
its `tnsnames.ora`:

```bash
export TNS_ADMIN=~/wallet_mydb
export ORACLE_WALLET_PASSWORD='...'
export ORACLE_DSN='admin/password@mydb_high'
onnx2oracle preflight
```

If the database allows TLS without a wallet, the connect string from the console is enough:

```bash
export ORACLE_DSN='admin/password@(description=(address=(protocol=tcps)...)...)'
```

Loading, verifying and replacing models were tested with Autonomous AI Database Free 23.26.4, which has the exact
tokenizer. `--share-weights` was not: the container has no usable directory.

## Credentials

The password can come from `ORACLE_DSN`, from `~/.onnx2oracle/config.toml` (written with mode 0600 by
`onnx2oracle config set dsn=...`), or from `--dsn`, which other users on the machine can see in the process list. It is
never printed. The order is `--dsn`, `--target local`, `ORACLE_DSN`, the config file, and finally the local Docker
database.
