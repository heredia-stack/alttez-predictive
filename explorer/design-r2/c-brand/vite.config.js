import { defineConfig } from "vite";
import { resolve } from "node:path";

export default defineConfig({
  base: "./",
  server: {
    port: 5173,
    strictPort: true,
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
    rollupOptions: {
      input: {
        overview: resolve(__dirname, "index.html"),
        streaks: resolve(__dirname, "streaks.html"),
      },
    },
  },
});
