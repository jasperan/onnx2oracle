# Quickstart

From nothing to a semantic search query, on your own machine. You need Python 3.10 or later and Docker.

## 1. Install

```bash
pip install onnx2oracle
```

## 2. Connect to a database

**If you have one:** Oracle AI Database 23ai or 26ai, with a user that may
[create models](production.md#privileges). Set its address once:

```bash
export ORACLE_DSN='user/password@host:1521/service'
```

**If you do not:** start [Oracle AI Database Free](https://www.oracle.com/database/free/) in Docker. The first start takes
a few minutes. The commands below find it without any setting.

```bash
onnx2oracle docker up
```

Either way, check that everything is in place. This loads and drops a tiny model:

```bash
onnx2oracle preflight
```

## 3. Load a model

```bash
onnx2oracle load all-MiniLM-L6-v2
```

```text
✓ sentence-transformers/all-MiniLM-L6-v2
  384 dims, mean pooling, normalized, max 256 tokens, fp32
✓ Connected to system@localhost:1521/FREEPDB1  exact tokenizer
✓ Built and checked against the original model  92 MB, 19.7 s
✓ Registered ALL_MINILM_L6_V2  4.2 s

SELECT VECTOR_EMBEDDING(ALL_MINILM_L6_V2 USING 'hello world' AS DATA) FROM dual;
```

You did not have to say how the model pools, how long its input may be, or how many dimensions it has. Those come
from the model's own repository.

## 4. Check it

```bash
onnx2oracle verify
```

```text
✓ Connected to system@localhost:1521/FREEPDB1
✓ ALL_MINILM_L6_V2 matches the original model  21 texts, worst cosine 1.000000
```

`verify` embeds 21 deliberately awkward texts through SQL, runs the original model locally, and compares the results. It
does that for every model onnx2oracle has loaded into the schema.

## 5. Search

Use any SQL client. For the local database, the user is `system`, the password `onnx2oracle` and the address
`localhost:1521/FREEPDB1`, or open a prompt inside the container:

```bash
docker exec -it onnx2oracle-oracle sqlplus system/onnx2oracle@FREEPDB1
```

Then run:

```sql
CREATE TABLE articles (
  id        NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  body      VARCHAR2(4000),
  embedding VECTOR(384, FLOAT32)
) TABLESPACE users;

INSERT INTO articles (body, embedding)
SELECT body,
       VECTOR_EMBEDDING(ALL_MINILM_L6_V2 USING body AS DATA)
FROM (
  SELECT 'Berlin has a population of 3.7 million.' AS body FROM dual UNION ALL
  SELECT 'The Brandenburg Gate is a famous landmark.' FROM dual UNION ALL
  SELECT 'Bananas are rich in potassium.' FROM dual
);

SELECT body
FROM   articles
ORDER  BY VECTOR_DISTANCE(
         embedding,
         VECTOR_EMBEDDING(
           ALL_MINILM_L6_V2 USING 'How many people live in Berlin?' AS DATA),
         COSINE)
FETCH  FIRST 1 ROW ONLY;
```

```text
Berlin has a population of 3.7 million.
```

`TABLESPACE users` is there because the local database connects as `SYSTEM`, whose default tablespace cannot hold
vectors. An application's own schema does not need it.

Next: [keep embeddings up to date, add an index, and rerank results](sql.md), or [choose a different model](models.md).
