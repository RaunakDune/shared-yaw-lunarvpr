# Local terrain inputs

The original full LROC GeoTIFFs were downloaded for this study. SHA-256 values below refer to the source files. The repository includes the station-centered cutouts for offline use.

| Product | Sampling | Source SHA-256 |
|---|---:|---|
| [NAC_DTM_APOLLO15](https://data.lroc.im-ldi.com/lroc/view_rdr_product/NAC_DTM_APOLLO15) | 2 m | adfc695c4cc5ccfc40db3fbed585f66259e60ab545c4d1451b20ebabb9725104 |
| [NAC_DTM_APOLLO16](https://data.lroc.im-ldi.com/lroc/view_rdr_product/NAC_DTM_APOLLO16) | 2 m | 27600cea35c19e53039affe5782828482f3590ef6f4654181557dcaf4b4359fd |
| [NAC_DTM_APOLLO17](https://data.lroc.im-ldi.com/lroc/view_rdr_product/NAC_DTM_APOLLO17) | 5 m | 3f7b5bb5a5c2ca62a0227e9e9444cf354048d038fe624a49a08d9e13d473392e |

The extractor reads the equirectangular CRS, applies its standard parallel, corrects the local east spacing at station latitude and interpolates the elevation at pixel centers. Grids cover ±250 m around each station in the existing station order. Apollo 16 and 17 have complete coverage across all 22 tiles. One Apollo 15 tile has missing data starting 218 m from its center, beyond all native lookups. The coarsening step averages finite elevations. Grid spacing and absolute map accuracy are distinct.

Run nac_tiles.py and overlap.py beside dense/terrain.py and spectral/sweep_links.py in the original Linux data layout to reconstruct the cached inputs. The cross-sweep extractor uses up to six candidates per photograph from a 256-word visual histogram per mission. It requires reciprocal descriptor matches and suppresses near-static sensor coordinates. It reads panorama identifiers for exclusions. It does not read station labels. Different OpenCV builds may return different matches.
