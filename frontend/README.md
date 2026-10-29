# NeuroAnvesha Frontend

React and Vite application. Run `npm install` then `npm run dev` from this directory.

The Dashboard reads `GET /dashboard/summary` through the shared API client. Set `VITE_API_BASE_URL` to the API root when it differs from `/api/v1`. The backend endpoint is described in `../docs/api-contract.md`; without a reachable API the page shows an error and does not display sample statistics.
