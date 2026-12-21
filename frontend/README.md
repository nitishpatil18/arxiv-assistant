# arxiv assistant frontend

react 19 and vite. a chat box that sends questions to the api and turns the `[paper_id]` citations in answers into links to arxiv.

```bash
npm install
npm run dev       # http://localhost:5173, api at VITE_API_URL or http://localhost:8000
npm run build
npm run lint
```

`.env.production` holds the deployed api url (`VITE_API_URL`).
