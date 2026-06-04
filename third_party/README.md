# Third-Party Integrations

Optional heavyweight integrations are not vendored in this repository.

## SSISv2

`object_shadow` can use an SSISv2 checkout for automatic object/shadow mask
extraction. Keep that checkout local under:

```text
third_party/SSIS/
```

The directory is ignored by git because it contains external code, local build
artifacts, and model weights. Configure paths with `.env` or environment
variables:

```text
SSIS_REPO_DIR=
SSIS_MODEL_PATH=
SSIS_CONFIG_PATH=
```
