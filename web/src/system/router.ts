// 화면 주소. 주소는 # 뒤에 둔다(#/classification/new). 그래서 서버는 TADA 화면으로 index.html 하나만 내주면 된다.
// system은 모듈을 모르므로, main.ts가 모듈 목록을 넘겨 주면 그 주소들을 끼워 넣는다.
import { createRouter, createWebHashHistory, type Router, type RouteRecordRaw } from 'vue-router'

import type { TadaModule } from '@/system/module'
import { recent } from '@/system/workspace'
import WorkspacePage from '@/system/pages/WorkspacePage.vue'
const HomePage = () => import('@/system/pages/HomePage.vue')
const JobsPage = () => import('@/system/pages/JobsPage.vue')
const ModelGraphPage = () => import('@/system/pages/ModelGraphPage.vue')
const ModelCleanupPage = () => import('@/system/pages/ModelCleanupPage.vue')
const ModelsPage = () => import('@/system/pages/ModelsPage.vue')
const NotFoundPage = () => import('@/system/pages/NotFoundPage.vue')
const SettingsPage = () => import('@/system/pages/SettingsPage.vue')

/** 공통 화면(홈, 설정, 모델, 작업 기록, 없는 화면)과 모듈 화면을 합친 라우터를 만든다. */
export function createAppRouter(modules: TadaModule[]): Router {
  const routes: RouteRecordRaw[] = [
    { path: '/', name: 'home', component: WorkspacePage },
    { path: '/datasets', name: 'datasets', component: WorkspacePage },
    { path: '/overview', name: 'overview', component: HomePage },
    { path: '/settings/:section?', name: 'settings', component: SettingsPage },
    // 옛 상태 화면 주소는 설정 › 상태로
    { path: '/status', redirect: '/settings/status' },
    { path: '/models', name: 'models', component: ModelsPage },
    { path: '/models/cleanup', name: 'models-cleanup', component: ModelCleanupPage },
    { path: '/models/graph', name: 'models-graph', component: ModelGraphPage },
    { path: '/jobs', name: 'jobs', component: JobsPage },
    ...modules.flatMap((module) => module.routes),
    // 위에서 못 찾은 주소는 모두 여기로 온다. 반드시 맨 뒤에 둔다.
    { path: '/:pathMatch(.*)*', name: 'not-found', component: NotFoundPage },
  ]
  const router = createRouter({
    history: createWebHashHistory(),
    routes,
    // 다른 화면으로 가면 맨 위부터 보여 준다. 같은 화면에서 주소 뒤 ?만 바뀌면(거르기, 문장 열기) 그대로 둔다.
    scrollBehavior: (to, from, savedPosition) => {
      if (savedPosition) return savedPosition
      const isSameScreen = to.path === from.path
      return isSameScreen ? false : { top: 0 }
    },
  })
  router.afterEach((to, _from, failure) => {
    // 파일 추가 폼이나 임시 필터, 개별 레코드 번호는 이어서 작업에 저장하지 않는다.
    if (failure || !to.params.datasetId || to.path.endsWith('/add')) return
    const view = to.query.view
    recent.value = to.path + (view === 'documents' || view === 'map' ? `?view=${view}` : '')
  })
  return router
}
