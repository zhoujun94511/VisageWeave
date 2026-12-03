import fs from 'node:fs'
import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

const certPath = process.env.VW_SSL_CERT
const keyPath = process.env.VW_SSL_KEY
const httpsConfig =
  certPath && keyPath && fs.existsSync(certPath) && fs.existsSync(keyPath)
    ? { cert: fs.readFileSync(certPath), key: fs.readFileSync(keyPath) }
    : undefined

const apiScheme = process.env.VW_API_SCHEME || (httpsConfig ? 'https' : 'http')
const apiPort = process.env.VW_API_PORT || '8010'
const apiTarget = `${apiScheme}://127.0.0.1:${apiPort}`

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    host: '0.0.0.0',
    allowedHosts: true,
    https: httpsConfig,
    proxy: {
      '/v1': {
        target: apiTarget,
        changeOrigin: true,
        ws: true,
        secure: false
      },
      '/healthz': {
        target: apiTarget,
        changeOrigin: true,
        secure: false
      }
    }
  }
})
