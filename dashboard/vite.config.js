import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// the api runs separately on :8000; everything under /api is proxied to it so
// the frontend has no absolute urls in it anywhere.
const proxy = {
  "/api": {
    target: process.env.VITE_API || "http://127.0.0.1:8000",
    changeOrigin: true,
    rewrite: (p) => p.replace(/^\/api/, ""),
  },
};

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy },
  preview: { port: 4173, proxy },
});
