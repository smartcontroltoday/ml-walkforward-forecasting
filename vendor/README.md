`honest_backtester-0.1.0-py3-none-any.whl` is the unmodified wheel of
honest-backtester (MIT), built with `uv build --wheel` from a clean clone of tag `v0.1.0`, commit
`fd2103939bd1a833830819799672a5d274d90d88`.

SHA-256: `060c0982850cd98600a3e7a47ffd467a23086ba9c8cf2f242f5a228f34d49463`

It is vendored so that a clean clone and CI work while the source repository is private. Once that
repository is public, the entry in `[tool.uv.sources]` can become a git dependency.

## Data

Real bars come from market-data-pipeline v0.1.0, a separate command line tool (`mdp`). It is not vendored
and not imported. This project only reads the Parquet or CSV file it exports: the columns `ts`, `symbol`,
`open`, `high`, `low`, `close`, `volume`, one row per symbol and session, `ts` timezone-aware. Any file in
that format works with `uv run mlwf run CONFIG --bars FILE --out DIR`.
