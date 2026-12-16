import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { fileURLToPath } from 'node:url';

export default defineConfig({
  plugins: [react()],
  publicDir: fileURLToPath(new URL('../素材', import.meta.url)),
  build: {
    rollupOptions: {
      input: {
        main: fileURLToPath(new URL('./index.html', import.meta.url)),
        depth: fileURLToPath(new URL('./depth-observation.html', import.meta.url)),
        spatial: fileURLToPath(new URL('./spatial-check.html', import.meta.url)),
        campus: fileURLToPath(new URL('./campus.html', import.meta.url)),
        classroom: fileURLToPath(new URL('./classroom.html', import.meta.url)),
        competition: fileURLToPath(new URL('./competition.html', import.meta.url)),
      },
    },
  },
  server: {
    port: 5173,
    strictPort: true,
    proxy: { '/api': 'http://127.0.0.1:4317' },
  },
});
