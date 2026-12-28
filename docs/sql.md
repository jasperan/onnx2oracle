# Using models from SQL

Every statement on this page is run against a live database by the test suite.

## Embed a column

```sql
CREATE TABLE articles (
  id        NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  body      VARCHAR2(4000),
  embedding VECTOR(384, FLOAT32)
);
```

Fill it for rows that already exist:

```sql
UPDATE articles
SET    embedding = VECTOR_EMBEDDING(ALL_MINILM_L6_V2 USING body AS DATA)
WHERE  embedding IS NULL;
```

And keep it correct from then on. The vector is part of the same transaction as the text, so the two can never
disagree:

```sql
CREATE OR REPLACE TRIGGER articles_embed
BEFORE INSERT OR UPDATE OF body ON articles
FOR EACH ROW
BEGIN
  SELECT VECTOR_EMBEDDING(ALL_MINILM_L6_V2 USING :NEW.body AS DATA)
  INTO   :NEW.embedding
  FROM   dual;
END;
/
```

PL/SQL cannot assign the function directly; it has to go through `SELECT ... INTO`.

## Search

```sql
SELECT id, body
FROM   articles
ORDER  BY VECTOR_DISTANCE(
         embedding,
         VECTOR_EMBEDDING(ALL_MINILM_L6_V2 USING :question AS DATA),
         COSINE)
FETCH  EXACT FIRST 10 ROWS ONLY;
```

The question is embedded once, not once per row. From some tens of thousands of rows on, add an index and ask for an
approximate answer:

```sql
CREATE VECTOR INDEX articles_vectors ON articles (embedding)
ORGANIZATION NEIGHBOR PARTITIONS
DISTANCE COSINE
WITH TARGET ACCURACY 95;
```

```sql
SELECT id, body
FROM   articles
ORDER  BY VECTOR_DISTANCE(
         embedding,
         VECTOR_EMBEDDING(ALL_MINILM_L6_V2 USING :question AS DATA),
         COSINE)
FETCH  APPROX FIRST 10 ROWS ONLY;
```

## Rerank

An embedding compresses a document before anyone has asked a question. A reranker reads the question and the document
together, which is slower and more accurate. Use both: vectors find candidates, the reranker orders them.

```bash
onnx2oracle load ms-marco-MiniLM-L-6-v2
```

```sql
WITH candidates AS (
  SELECT id, body
  FROM   articles
  ORDER  BY VECTOR_DISTANCE(
           embedding,
           VECTOR_EMBEDDING(ALL_MINILM_L6_V2 USING :question AS DATA),
           COSINE)
  FETCH  APPROX FIRST 20 ROWS ONLY
)
SELECT id, body,
       PREDICTION(MS_MARCO_MINILM_L_6_V2
                  USING :question AS DATA1, body AS DATA2) AS score
FROM   candidates
ORDER  BY score DESC
FETCH  FIRST 5 ROWS ONLY;
```

Reading 20 documents of 300 words takes a few seconds on two CPUs ([benchmarks](benchmarks.md#speed)), so for
interactive search rerank fewer or shorter ones.

The score is the model's raw output, not a probability. For a value between 0 and 1, use `1 / (1 + EXP(-score))`.

## Models that expect a prompt

Some models are trained with a prefix that says what the text is for, and lose accuracy without it.
`onnx2oracle inspect` and `load` show it for the presets, and for repositories that declare it. Add it in SQL:

```sql
SELECT VECTOR_EMBEDDING(
         MULTILINGUAL_E5_SMALL USING 'passage: ' || body AS DATA)
FROM   articles;
```

A column and its prompt together may have 4,000 bytes. For longer text, see the next section.

|Model|Documents|Queries|
|---|---|---|
|`multilingual-e5-*`|`passage: `|`query: `|
|`nomic-embed-text-v1`|`search_document: `|`search_query: `|
|`bge-*-en-v1.5`|none|`Represent this sentence for searching relevant passages: `|
|`all-*`, `paraphrase-*`|none|none|

## Long documents

Models stop reading at their own limit, often 256 or 512 tokens, without telling you. The database has limits too: a
`CLOB` of more than 4,000 bytes raises `ORA-22835`, and a bind variable may have 32,767. Split long documents and embed the
pieces:

```sql
SELECT d.id, c.chunk_offset,
       VECTOR_EMBEDDING(
         ALL_MINILM_L6_V2 USING c.chunk_text AS DATA) AS embedding
FROM   articles d,
       VECTOR_CHUNKS(
         d.body BY words MAX 180 OVERLAP 20 SPLIT BY recursively) c;
```

`d.body` may be a `CLOB` here. 180 English words are roughly 240 tokens, which fits a 256-token model.
