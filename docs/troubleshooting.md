# Troubleshooting

Start with `onnx2oracle preflight`. It exercises the same path as a real load.

|Message|Meaning|What to do|
|---|---|---|
|`ORA-01031: insufficient privileges`|The user may not create models.|`GRANT CREATE MINING MODEL TO user;`|
|`ORA-01489: result of string concatenation is too long`|A prompt and a text together exceed 4,000 bytes.|`'passage: ' \|\| SUBSTRB(body, 1, 3990)`, or [split the document](sql.md#long-documents).|
|`ORA-04036: PGA memory ... exceeds PGA_AGGREGATE_LIMIT`|The model does not fit in memory. Oracle AI Database Free allows 2 GB in total.|Use a smaller model or `--precision int8`, or raise the limit.|
|`ORA-22835: Buffer too small`|A `CLOB` of more than 4,000 bytes.|[Split the document](sql.md#long-documents).|
|`ORA-27300: ... failed with status: 12`|`--share-weights` ran out of shared memory, usually in a container.|Start the container with `--shm-size=2g`. `onnx2oracle docker up` does.|
|`ORA-29280: invalid directory object`|`--share-weights` cannot write to the directory.|[Grant access to one](production.md#one-copy-of-the-weights).|
|`ORA-40284: model does not exist`|Wrong name, or the model belongs to another schema.|`onnx2oracle list`, or qualify the name.|
|`ORA-43853: VECTOR type cannot be used ... tablespace "SYSTEM"`|You are connected as `SYSTEM` or `SYS`.|Add `TABLESPACE users` to `CREATE TABLE`, or use a schema of its own.|
|`ORA-54401: ... is not a registered function/op`|A file built for a newer database.|Export again with `--compat`.|
|`ORA-54483: not enough memory`|The space for shared weights is full.|Unshare a model or raise `PGA_AGGREGATE_LIMIT`.|

## verify says the model does not match

This should not happen, because the same comparison passed before the model was loaded. A database upgrade or a different
CPU can change arithmetic. Load the model again with `--force`; if that does not help, please
[open an issue](https://github.com/jasperan/onnx2oracle/issues) with the output of `verify` and `preflight`.

## Search results are poor, but verify passes

Then the database is doing what the model does, and the cause is elsewhere. In order of likelihood:

1. The model expects a [prompt](sql.md#models-that-expect-a-prompt) that is missing.
2. Documents are longer than the model reads, so everything after the first 256 or 512 tokens is ignored.
3. The column holds vectors from a different model or precision.
4. The model was not trained on the language.
