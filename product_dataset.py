"""Compatibility wrapper re-exporting product dataset helpers from ``product_lookup``."""

from product_lookup import (
    DATASET_SOURCE_LABEL,
    DATASET_SOURCE_NAME,
    DEFAULT_DATASET_PATH,
    DatasetLoadError,
    ProductLookupResult,
    ProductMatch,
    ProductRecord,
    load_product_dataset,
    lookup_products,
    normalize_lookup_text,
    resolve_dataset_path,
    search_products,
    validate_ingredient_text,
)

__all__ = [
    "DATASET_SOURCE_LABEL",
    "DATASET_SOURCE_NAME",
    "DEFAULT_DATASET_PATH",
    "DatasetLoadError",
    "ProductLookupResult",
    "ProductMatch",
    "ProductRecord",
    "load_product_dataset",
    "lookup_products",
    "normalize_lookup_text",
    "resolve_dataset_path",
    "search_products",
    "validate_ingredient_text",
]
