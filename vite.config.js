import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  publicDir: 'public',
  build: { outDir: 'dist', emptyOutDir: true, chunkSizeWarningLimit: 5000 },
  test: { environment: 'node', include: ['tests/**/*.test.js'] },
});
