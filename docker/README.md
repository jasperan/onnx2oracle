# Local Oracle AI Database Free

```bash
onnx2oracle docker up            # start and wait until it accepts connections
onnx2oracle docker logs
onnx2oracle docker down          # keeps the data; add --volumes to delete it
```

`docker compose up -d` in this directory does the same without waiting. The first start takes a few minutes while the
database is created.

|Setting|Default|Variable|
|---|---|---|
|Password of `system`|`onnx2oracle`|`ORACLE_PWD`, before the first start|
|Port|`1521`|`ORACLE_PORT`|
|Image|`container-registry.oracle.com/database/free:latest`|`ORACLE_IMAGE`|

The port is published on 127.0.0.1 only. `onnx2oracle ... --target local` reads the same variables, and wins over
`ORACLE_DSN` and the configuration file.

If Oracle's registry is not reachable, use the community image:

```bash
ORACLE_IMAGE=gvenzl/oracle-free:latest onnx2oracle docker up
```
