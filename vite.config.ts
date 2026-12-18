import { defineConfig } from 'vite';

// Relative base so the same build works at a domain root or in a GitHub Pages sub-folder.
export default defineConfig({
  base: './',
  build: {
    rollupOptions: { input: { main: 'index.html', print: 'print.html' } },
  },
});
