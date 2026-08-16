# Data formats

## Training table

CSV or XLSX with numeric columns:

```text
C1,C2,C3,C4,C5,ALT,MAT,AP,pH,Rs_obs
```

## Baseline table

CSV or XLSX with one unique row per grid cell:

```text
grid_id,C1,C2,C3,C4,C5,MAT,AP,pH
```

## Driver files

Every `alt_path`, `mat_path`, and `ap_path` in a manifest points to a CSV with:

```text
grid_id,value
```

The grid identifiers must match the baseline table exactly. This generic interface deliberately avoids assumptions about source raster names or directory structures. Raster data should be converted to this table while preserving grid order and identifiers.

## Historical manifest

```text
year,alt_path,mat_path,ap_path
```

Years must be continuous. The program sorts them in descending order during inversion.

## Future manifest

```text
scheme,scenario,climate_model,year,alt_path,mat_path,ap_path
```

Each `scheme/scenario/climate_model/year` combination must be unique. Each group starts from the same baseline carbon pools and is projected independently.

## Units

The code does not silently convert units. Input carbon stocks and emissions should use consistent areal units. If `cell_area_m2` is supplied, summed carbon values are additionally converted to Pg using `sum * cell_area_m2 / 1e12`.
