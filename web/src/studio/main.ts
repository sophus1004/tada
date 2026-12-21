// 스튜디오 페이지(/studio/)를 켠다. TADA와 따로 된 서비스라 자기 앱 · 자기 주소(#/…)를 만든다.
// 글꼴 · 공통 모양 · 테마 기억은 TADA와 같은 것을 쓰고, 스튜디오 머리 띠의 색만 studio.css에 더한다.
import 'pretendard/dist/web/variable/pretendardvariable-dynamic-subset.css'
import '@/system/globals.css'
import '@/studio/studio.css'

import { createApp } from 'vue'

import { applyTheme } from '@/system/theme'
import { createStudioRouter } from '@/studio/routes'
import StudioApp from '@/studio/StudioApp.vue'

applyTheme()
createApp(StudioApp).use(createStudioRouter()).mount('#app')
