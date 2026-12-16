"""Small xarray helpers shared by the models and their tests."""

import xarray as xr


def promote_to_coordinate(array, units, dims):
    """Turn an array of values into a coordinate, so a model can be scanned over it."""
    return xr.DataArray(array * units, coords={f"dim_{dims}": array})
