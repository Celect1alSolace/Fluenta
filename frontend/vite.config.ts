import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

const loopback = {
  host: 'localhost',
  port: 5173,
  strictPort: true,
  proxy: {
    '/api': { target: 'http://localhost:8000' },
    '/ws': { target: 'ws://localhost:8000', ws: true },
  },
}

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: loopback,
  preview: loopback,
})
