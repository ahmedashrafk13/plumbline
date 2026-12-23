import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base "./" so the static build works from any sub-path (GitHub Pages).
export default defineConfig({
  base: "./",
  plugins: [react()],
  server: { proxy: { "/v1": "http://127.0.0.1:7300" } },
  build: { outDir: "dist", chunkSizeWarningLimit: 600 },
});
