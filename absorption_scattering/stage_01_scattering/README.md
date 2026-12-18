# Stage 1 · Scattering and turtle contrast

[5 m comparison](results/comparison_5m.png) · [10 m comparison](results/comparison_10m.png) · [Marked shell and sand regions](results/measurement_regions.png)

![5 m comparison](results/comparison_5m.png)

![10 m comparison](results/comparison_10m.png)

Contrast is 1 minus the ratio of mean linear shell luminance to mean linear sand luminance. Larger values indicate a darker shell relative to the sand. Yellow outlines the shell region and red outlines the sand region in the marked reference.

| Type | Depth (m) | Scattering | Record | Cruise | Scattering at 550 nm (per metre) | Contrast | Change from shared fixed (percentage points) |
|---|---:|---|---|---|---:|---:|---:|
| II | 5 | Shared fixed | baseline |  | 0.173 | 0.897 | 0.0 |
| II | 10 | Shared fixed | baseline |  | 0.173 | 0.898 | 0.0 |
| II | 5 | Type fixed | reference |  | 0.358 | 0.817 | -8.0 |
| II | 10 | Type fixed | reference |  | 0.358 | 0.825 | -7.2 |
| II | 5 | Low | WH:276.0 | jes9906 | 0.127 | 0.917 | 2.0 |
| II | 10 | Low | WH:276.0 | jes9906 | 0.127 | 0.921 | 2.4 |
| II | 5 | Middle | WH:299.0 | jes9906 | 0.165 | 0.899 | 0.2 |
| II | 10 | Middle | WH:299.0 | jes9906 | 0.165 | 0.899 | 0.1 |
| II | 5 | High | WH:288.0 | jes9906 | 0.245 | 0.869 | -2.8 |
| II | 10 | High | WH:288.0 | jes9906 | 0.245 | 0.877 | -2.1 |
| III | 5 | Shared fixed | baseline |  | 0.173 | 0.896 | 0.0 |
| III | 10 | Shared fixed | baseline |  | 0.173 | 0.892 | 0.0 |
| III | 5 | Type fixed | reference |  | 0.980 | 0.575 | -32.1 |
| III | 10 | Type fixed | reference |  | 0.980 | 0.424 | -46.9 |
| III | 5 | Low | WH:275.0 | jes9906 | 0.234 | 0.867 | -2.9 |
| III | 10 | Low | WH:275.0 | jes9906 | 0.234 | 0.869 | -2.3 |
| III | 5 | Middle | WH:2264.0 | pb122 | 0.293 | 0.842 | -5.4 |
| III | 10 | Middle | WH:2264.0 | pb122 | 0.293 | 0.845 | -4.8 |
| III | 5 | High | WH:2321.0 | lter03 | 0.359 | 0.809 | -8.8 |
| III | 10 | High | WH:2321.0 | lter03 | 0.359 | 0.818 | -7.5 |

The Type II fitted absorption draw 0 and Type III pilot draw 0 were held fixed within type. Shared fixed uses the previous three scattering anchors. Type fixed uses the Solonenko–Mobley anchors for each type. Campaign columns use native positive Williamson & Hollins total scattering bands, interpolated linearly and held constant past their endpoints. Campaign values may be derived from attenuation minus absorption. Selection uses the minimum, lower median and maximum s550 among eligible development records. These sensitivity runs pair the selected scattering with synthetic absorption.

Mitsuba used the same 1 m camera range, surface light, g = 0.9 and exposure. Each image averages two independent 256-sample renders in linear RGB. The CSV includes per-seed contrast.

[Contrast measurements](results/contrast.csv) · [Spectra, provenance and settings](results/conditions.json) · [Render script](render.py)
