// 화면 빌드 설정.
// 개발 중(pnpm dev)에는 5173 포트로 화면을 열고, API 요청은 8000 포트의 TADA로 넘긴다.
// 빌드 결과(dist/)는 FastAPI가 / 에서 내주므로 파일 주소를 상대 경로(./)로 만든다.
// TADA(/), 스튜디오(/studio/), 예시 전용 데모(/demo/)를 별도 페이지로 빌드한다.
import tailwindcss from '@tailwindcss/vite'
import vue from '@vitejs/plugin-vue'
import { defineConfig } from 'vite'

// TADA API 서버 주소. 런처가 켜는 기본 주소와 같다.
const API_SERVER = 'http://127.0.0.1:8000'

export default defineConfig({
  base: './',
  plugins: [vue(), tailwindcss()],
  build: {
    rolldownOptions: {
      // 자주 쓰이는 공통 코드만 묶어 첫 화면의 작은 파일 요청을 줄인다.
      output: {
        codeSplitting: {
          groups: [
            { name: 'shared', test: /node_modules/, minShareCount: 6 },
            { name: 'common', test: /src\//, minShareCount: 8 },
          ],
        },
      },
      input: { tada: 'index.html', studio: 'studio/index.html', demo: 'demo/index.html' },
    },
  },
  resolve: {
    // '@/system/http'처럼 src 아래를 절대 경로로 쓴다.
    alias: { '@': '/src' },
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    // 5173이 이미 쓰이면 다른 포트로 몰래 옮기지 않고 멈춘다.
    strictPort: true,
    proxy: {
      '/api': API_SERVER,
      '/healthz': API_SERVER,
      '/readyz': API_SERVER,
    },
  },
})
