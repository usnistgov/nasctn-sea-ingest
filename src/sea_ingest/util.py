import pandas as pd
from frozendict import frozendict
import numpy as np


def _iso_to_datetime(s, tz=None):
    """
    Returns a timezone-aware datetime from a metadata timestamp string.

    Args:
        s (str): The ISO 8601 timestamp string.
        tz (str, optional): The timezone to convert to. Defaults to None.

    Returns:
        pd.Timestamp: The timezone-aware datetime.
    """
    if tz is None:
        return pd.Timestamp(np.datetime64(s[:-1])).tz_localize("utc")
    else:
        return pd.Timestamp(np.datetime64(s[:-1])).tz_localize("utc").tz_convert(tz)


class _CachedDataFrameInitializer:
    """
    Introspection on dtypes slows down new pandas DataFrame objects.

    Cache them for repeated dataframe generation.
    """

    def __init__(self):
        """
        Initializes the _CachedDataFrameInitializer.
        """
        self.cache = {}

    def DataFrame(self, values, cache_key, index=None, columns=None, dtype=None, **kws):
        """
        Creates a cached pandas DataFrame.

        Args:
            values (array-like): The data to be stored in the DataFrame.
            cache_key (str): The key to use for caching the DataFrame.
            index (Index or array-like, optional): The index to use for the DataFrame. Defaults to None.
            columns (Index or array-like, optional): The column labels to use for the DataFrame. Defaults to None.
            dtype (dtype, optional): The data type to use for the DataFrame. Defaults to None.
            **kws: Additional keyword arguments to pass to the DataFrame constructor.

        Returns:
            pd.DataFrame: The created DataFrame.
        """
        dtype = self.cache.get((cache_key, "dtype"), None)

        df = pd.DataFrame(values, index=index, columns=columns, dtype=dtype, **kws)

        self.cache[(cache_key, "dtype")] = df.dtypes.values

        return df


cpd = _CachedDataFrameInitializer()


def localize_timestamps(dfs: dict, tz: str = None) -> dict:
    """
    Convert the 'datetime' index level of all DataFrames in `dfs` to timezone `tz`.

    Args:
        dfs (dict): Dictionary of DataFrames returned by `read_seamf` or `read_seamf_zipfile`.
        tz (str, optional): Target timezone. Defaults to `dfs['sensor_metadata']['timezone']`.

    Returns:
        dict: The updated dictionary of DataFrames.
    """
    if dfs is None:
        return None
    if tz is None:
        tz = dfs["sensor_metadata"]["timezone"]

    for key, df in list(dfs.items()):
        if isinstance(df, pd.DataFrame) and "datetime" in df.index.names:
            if isinstance(df.index, pd.MultiIndex):
                level_pos = df.index.names.index("datetime")
                dt_level = df.index.levels[level_pos]
                converted = (
                    dt_level.tz_localize("UTC").tz_convert(tz)
                    if dt_level.tz is None
                    else dt_level.tz_convert(tz)
                )
                df.index = df.index.set_levels(converted, level="datetime")
            else:
                df.index = (
                    df.index.tz_localize("UTC").tz_convert(tz)
                    if df.index.tz is None
                    else df.index.tz_convert(tz)
                )
    return dfs

def _flatten_dict(d) -> frozendict:
    ret = {}
    for k, v in dict(d).items():
        if isinstance(v, (dict, frozendict)):
            ret.update({k + "_" + ksub: vsub for ksub, vsub in v.items()})
        else:
            ret[k] = v

    return frozendict(ret)


def trace(dfs: dict, type: str = None, *columns: str, **inds) -> pd.DataFrame:
    """indexing shortcut for dictionaries of SEA pd.DataFrame data tables.

    Args:
        dfs: a dictionary of pandas DataFrame objects
        type: table name key (e.g., 'pfp', 'psd', 'channel_metadata', etc.)
        columns: if specified, the sequence of columns to select (otherwise all)
        inds: the index value to select, keyed on the label name
    """
    if isinstance(dfs, dict):
        if type is None:
            raise ValueError(
                'when "dfs" is a dictionary of dataframes, must pass a string key to select a dataframe'
            )
        ret = dfs[type]
    else:
        ret = dfs

    if len(inds) > 0:
        ret = ret.xs(
            key=tuple(inds.values()), level=tuple(inds.keys()), drop_level=True
        )

    if len(columns) > 1:
        ret = ret[list(columns)]
    if len(columns) == 1:
        # this is actually a bit dicey, as it forces returning a series.
        # you might deliberately want to pass in a length-1 list to force
        # dataframe?
        ret = ret[columns[0]]

    return ret


def _cartesian_multiindex(i1: pd.MultiIndex, i2: pd.MultiIndex) -> pd.MultiIndex:
    """combine two MultiIndex objects as a cartesian product.

    The result is equivalent to the index of a DataFrame produced by concatenating
    a DataFrame with index i2 at each row in i1, but this is faster

    """
    return pd.MultiIndex(
        codes=(
            np.repeat(i1.codes, len(i2), axis=1).tolist()
            + np.tile(i2.codes, len(i1)).tolist()
        ),
        levels=i1.levels + i2.levels,
        names=i1.names + i2.names,
        verify_integrity=False
        # dtype=list(i1.dtypes.values)+list(i2.dtypes.values)
    )
