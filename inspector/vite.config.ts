import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the SPA proxies API calls to the Runlet server on :8000.
// In production `npm run build` writes dist/, which `create_app(..., ui_dir=...)`
// serves from the same origin.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/health": "http://127.0.0.1:8000",
      "/conversations": "http://127.0.0.1:8000",
      "/maintenance": "http://127.0.0.1:8000",
    },
  },
});
