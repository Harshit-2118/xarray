import pandas as pd
import pytest
import xarray as xr


@pytest.mark.parametrize("dtype", ["Int64", "boolean", "Float64"])
@pytest.mark.parametrize("incomplete", [False, True])
def test_nullable_grid(dtype, incomplete):
    idx = pd.MultiIndex.from_product([["a", "b"], [0, 1]], names=["x", "y"])
    df = pd.DataFrame({"v": pd.array([1, None, 0, 1], dtype=dtype)}, index=idx)
    rows = [2, 0, 1] if incomplete else [2, 0, 1, 3]
    source = df.iloc[rows]
    ds = xr.Dataset.from_dataframe(source)
    pd.testing.assert_frame_equal(ds.to_dataframe(), source.reindex(idx))
    reverse = source.reindex(idx).swaplevel().sort_index()
    pd.testing.assert_frame_equal(ds.to_dataframe(dim_order=["y", "x"]), reverse)
