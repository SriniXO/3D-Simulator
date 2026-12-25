import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The helper that "Start simulator.bat" runs. It turns photos into rooms.
const HELPER = 'http://127.0.0.1:8765'

export default defineConfig({
  base: './',
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': {
        target: HELPER,
        changeOrigin: true,
        configure(proxy) {
          // The helper refuses requests from other websites. Only this page's own requests are passed on as the
          // helper's own; any other Origin stays as it is, so the helper still refuses it.
          proxy.on('proxyReq', (proxyReq, req) => {
            if (req.headers.origin === `http://${req.headers.host}`) proxyReq.setHeader('Origin', HELPER)
          })
        },
      },
    },
  },
})
