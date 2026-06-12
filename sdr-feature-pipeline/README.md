# SDR Feature Pipeline — API Registry

Boilerplate for the **environmental data stream** that runs in parallel to the
SDR I/Q stream and is cross-referenced inside the Go ML correction layer.

```
[SDR Hardware + GPSDO + White Rabbit]
                 │ raw high-speed I/Q + precision timestamps
                 ▼
          ┌──────────────┐
          │  Go Core App │  high-throughput, low-latency buffering
          └──────┬───────┘
                 │ downsampled, timestamped I/Q  (gRPC / UNIX socket)
                 ▼
          ┌──────────────────┐
          │ Python ML Service│  ← this repo: ingests Go stream + env APIs,
          └──────────────────┘    runs inference to clean noise
```

This repo implements the **Python ML service ingest side**: the API Registry
and the feature-matrix compiler that assembles the unified environmental
feature vector.

## Layout

```
api_registry/
├── __init__.py            # registry assembly: build_registry(), MODULE_CLASSES
├── base.py                # BaseAPIClient + APIReading + CompositeModule
├── space_weather.py       # NOAA SWPC (RTSW/Kp/USTEC/GOES), INTERMAGNET, SuperMAG
├── atmospheric.py         # ECMWF ERA5, NWS stations, OpenWeatherMap, IGRA/COSMIC-2
├── aviation_cat.py        # AWC GTG / EDR, NCAR shear vectors
├── particulate.py         # NESDIS VOLCAT, CAMS aerosols
└── geodetic.py            # USGS seismics, Synoptic mesonet
feature_matrix_compiler.py # abstract compiler -> unified time-series X vector
orchestrator.py            # SWPC + OWM + dummy SDR -> pandas -> Matplotlib demo
```

## Feature vector

The compiler exports a time-series array whose rows are:

```
X = [B_space, TEC_ionosphere, T_troposphere, EDR_turbulence, M_ash_loading, P_barometric]
```

| Axis             | Unit        | Primary source(s)                       |
|------------------|-------------|-----------------------------------------|
| `B_space`        | nT          | NOAA RTSW IMF Bz, SuperMAG SML/SMR      |
| `TEC_ionosphere` | TECU        | NOAA US-TEC                             |
| `T_troposphere`  | m           | ECMWF ERA5 zenith total delay          |
| `EDR_turbulence` | m^2/3 s^-1  | AWC GTG eddy dissipation rate          |
| `M_ash_loading`  | g/m²        | NESDIS VOLCAT                          |
| `P_barometric`   | hPa         | OpenWeatherMap / NWS surface pressure  |

## Mock-first design

Every client subclasses `BaseAPIClient` and defaults to `force_mock=True`, so the
whole pipeline runs end-to-end with **no credentials or network**. Each client
synthesizes physically-plausible values via `_mock_readings()`.

To go live for a source:
1. Implement `_parse(raw)` for that client (several are already stubbed in).
2. Supply any API key (`api_key=...`) and pass `force_mock=False`.

## Run

```bash
pip install -r requirements.txt

# Compile + normalize the unified feature matrix (prints a sample vector):
python feature_matrix_compiler.py

# Orchestration + visualization demo (writes enip_timeseries.png):
python orchestrator.py --steps 30

# Attempt live calls (needs network / OWM key):
python orchestrator.py --live --api-key "$OPENWEATHERMAP_API_KEY"
```

## Tests

```bash
python -m pytest -q          # or: python tests/test_smoke.py
```
