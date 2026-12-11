import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/analyze-image': 'http://localhost:8000',
      '/analyze-video-buffer': 'http://localhost:8000',
      '/health': 'http://localhost:8000',
    },
  },
})
