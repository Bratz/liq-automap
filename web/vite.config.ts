import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev: the page on 3020 (vam-portal owns 3000, uc05 3010), /api proxied to the API on 8070.
export default defineConfig({
  plugins: [react()],
  server: { port: 3020, strictPort: true, proxy: { "/api": "http://localhost:8070" } },
});
