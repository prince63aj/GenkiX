import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwind from '@tailwindcss/vite'
export default defineConfig({
 plugins:[react(),tailwind()],
 // Cache the chart library independently across dashboard edits.
 build:{rollupOptions:{output:{manualChunks(id){
  if(id.includes('/node_modules/recharts/'))return 'charts'
 }}}},
 server:{host:'127.0.0.1',strictPort:true,proxy:{'/api':{target:'http://127.0.0.1:8000',ws:true,changeOrigin:true}}},
})
