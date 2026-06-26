# Data files

The scripts expect two double-precision little-endian binary files:

- `zeross.bin`: zeta-zero ordinates.
- `zLamb.bin`: Lambert-W Riemann-von Mangoldt background ordinates.

Included archive paths:

```text
data/zeross.bin
data/zLamb.bin
```

Default local source paths:

```text
/Users/vcasana/Documents/SN_CN/8_BINS/zeross.bin
/Users/vcasana/Documents/SN_CN/8_BINS/zLamb.bin
```

The scripts load all paired entries:

```python
N = min(len(zeross), len(zLamb))
```

No hard-coded truncation to 2,000,000 is used unless explicitly requested for historical reproduction.
