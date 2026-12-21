# Performance Strategy

## Hot paths
- Streamlit dashboard reruns in `artifacts/dashboard/main.py`; sidebar changes regenerate the simulation and Matplotlib charts. Monte Carlo computation is cached but runs inline when its tab is opened; sensitivity sweeps now run in a background thread pool with progress polling.
- API health route in `artifacts/api-server/src/routes/health.ts`; observed health requests take 0–12 ms and request volume is low in available logs.

## Large / growing tables
- No application database queries or table definitions are present. `lib/db/src/schema/index.ts` is an empty schema stub, and no migrations are present.

## Dismissed categories
- (None yet)
