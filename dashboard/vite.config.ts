import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// The Chirayu FastAPI service (uvicorn api:app --port 8000). It sends no CORS headers, so the dashboard reaches
// it through this server at /api, in development and in preview alike. Override with CHIRAYU_API.
const target = process.env.CHIRAYU_API ?? "http://127.0.0.1:8000";
const proxy = { "/api": { target, changeOrigin: true, rewrite: (p: string) => p.replace(/^\/api/, "") } };

// Relative base so the built site opens from any folder or file server.
export default defineConfig({ base: "./", plugins: [react(), tailwindcss()], server: { proxy }, preview: { proxy } });
