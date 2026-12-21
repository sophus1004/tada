<!-- 모든 작업이 한 데이터셋의 동일한 상태를 바라보는 데모 셸 -->
<script setup>
import { computed, ref, onMounted, onUnmounted, watch, nextTick } from 'vue'
import {
  House,
  Trash2,
  Check,
  Database,
  History,
  Search,
  ChevronRight,
  Plus,
  ArrowRight,
  CircleHelp,
  PanelLeft,
  X,
  RotateCcw,
  Monitor,
  Filter,
  Download,
  Star,
  ChevronDown,
  Menu,
  Boxes,
  Workflow,
  Settings,
  Sparkles,
  FileUp,
  Undo2,
  ArrowLeft,
} from '@lucide/vue'
import { kinds } from './data'
import {
  error,
  state,
  base,
  loading,
  offline,
  restore,
  collections,
  route,
  id,
  view,
  kind,
  dataset,
  go,
  jump,
  rowsOf,
  active,
  trash,
  menu,
  parent,
  tabs,
  notice,
  notify,
  undo,
  canUndo,
  lastChange,
  prepare,
  fmt,
  sections,
} from './store'
import mark from '../src/brand/tada.svg'
import art from './layers.svg'
import Overview from './Overview.vue'
import Records from './Records.vue'
import Assistant from './Assistant.vue'
import Review from './Review.vue'
import Models from './Models.vue'
import Transfer from './Transfer.vue'
import Tools from './Tools.vue'
import Events from './Events.vue'
import Diagnosis from './Diagnosis.vue'
import DocumentReview from './DocumentReview.vue'
import SearchGuide from './SearchGuide.vue'
import { currentDiagnosis, diagnosis, searchNext } from './diagnosis'
import { hasQuery, hasNegative } from './searchFlow'
import './workspace.css'

const nav = [
  ['home', '홈', House],
  ['sets', '데이터셋', Database],
  ['log', '작업 기록', History],
  ['library', '모델 관리', Boxes],
  ['studio', '스튜디오', Workflow],
  ['settings', '시스템 설정', Settings],
]
const collapsed = ref(false),
  mobile = ref(false),
  modal = ref(''),
  dialog = ref(),
  term = ref(''),
  query = ref(''),
  type = ref('')
const title = computed(() => dataset.value?.name || nav.find((n) => n[0] === id.value)?.[1] || '홈')
const pinned = computed(() => state.pinned.map((k) => collections.value.find((d) => d.id === k)).filter(Boolean))
const current = computed(() => collections.value.find((d) => d.id === state.recent) || collections.value[0])
const recentReport = computed(() => status(current.value))
const atDiagnosis = computed(() => ['overview', 'diagnosis'].includes(view.value))
const counts = computed(() => {
  const rows = active.value
  if (kind.value === 'search')
    return [
      '사용 중 ' + fmt(rows.length) + '행',
      '고유 본문 ' + fmt(new Set(rows.map((r) => r.text.trim()).filter(Boolean)).size) + '개',
      '질문 ' + fmt(rows.filter(hasQuery).length) + '건',
      '오답 연결 ' + fmt(rows.filter(hasNegative).length) + '건',
    ]
  if (kind.value === 'classify')
    return ['문장 ' + fmt(rows.length) + '건', '라벨 ' + new Set(rows.map((r) => r.label)).size + '종']
  if (kind.value === 'judge')
    return ['실행 ' + fmt(rows.length) + '건', '판정 ' + fmt(rows.filter((r) => r.verdict).length) + '건']
  return ['대화 ' + fmt(rows.length) + '건', '응답 ' + fmt(rows.filter((r) => r.answer?.trim()).length) + '건']
})
const results = computed(() =>
  collections.value.filter(
    (d) =>
      (!type.value || d.kind === type.value) &&
      (d.name + kinds[d.kind].name).toLowerCase().includes(term.value.trim().toLowerCase()),
  ),
)
const commands = computed(() => {
  const entries = nav.map(([path, name]) => ({ path, name, detail: '작업 공간' }))
  for (const d of [current.value, ...collections.value.filter((d) => d !== current.value)]) {
    entries.push({ path: d.id, name: d.name, detail: kinds[d.kind].name })
    if (!query.value.trim()) continue
    for (const [main, children] of Object.entries(sections(d.kind)))
      for (const key of [main, ...children]) {
        const name =
          { queries: '질문 만들기 · 질의 생성', negative: '오답 연결 · 하드 네거티브', corpus: '문서 나누기 · 코퍼스' }[
            key
          ] || tabs[key]
        entries.push({ path: d.id + '/' + key, name, detail: d.name })
      }
  }
  return entries
    .filter((c) => (c.name + c.detail).toLowerCase().includes(query.value.trim().toLowerCase()))
    .slice(0, 25)
})
function close() {
  dialog.value?.close()
  modal.value = ''
  mobile.value = false
}
function navigate(path) {
  close()
  go(path)
}
function open(name) {
  modal.value = name
  query.value = ''
  dialog.value.showModal()
  nextTick(() => dialog.value.querySelector('input')?.focus())
}
function retry() {
  window.location.reload()
}
function change() {
  close()
  notice.value = null
  route.value = location.hash.slice(1) || 'home'
  if (id.value === 'new' && !Object.hasOwn(kinds, view.value)) route.value = 'home'
  if (id.value !== 'new' && !dataset.value && !nav.some((n) => n[0] === id.value)) route.value = 'home'
  prepare()
  document.title = title.value + ' · TADA Demo'
  window.scrollTo(0, 0)
}
function togglePin() {
  state.pinned = state.pinned.includes(id.value)
    ? state.pinned.filter((k) => k !== id.value)
    : [...state.pinned, id.value]
}
function reset() {
  route.value = 'home'
  Object.assign(state, base())
  type.value = term.value = ''
  close()
  location.hash = 'home'
  notify('데모 예시를 복원했습니다.')
}
function keys(e) {
  if (document.querySelector('dialog[open]') && !modal.value) return
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault()
    open('find')
    return
  }
  if (e.key === 'Escape') mobile.value = false
  if (modal.value || mobile.value || ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'j' && dataset.value) {
    e.preventDefault()
    jump('ai')
  }
  if (!e.ctrlKey && !e.metaKey && e.key.toLowerCase() === 'z' && lastChange.value) undo(lastChange.value)
}
function status(d) {
  const rows = rowsOf(d).filter((r) => !r.trash)
  const result = diagnosis(rows, d.kind, d.id)
  const next = d.kind === 'search' ? searchNext(rows, result, state.drafts[d.id]) : result.next
  return { count: rows.length, label: [next.title, next.value].filter(Boolean).join(' '), ...next }
}
const table = computed(() => results.value.map((d) => ({ d, info: status(d) })))
const screen = computed(() => {
  if (view.value === 'ai') return Assistant
  if (view.value === 'documents') return DocumentReview
  if (view.value === 'imports') return Transfer
  return {
    overview: Overview,
    data: Records,
    review: Review,
    training: Models,
    models: Models,
    export: Transfer,
  }[parent.value]
})
onMounted(async () => {
  await restore()
  if (!error.value) change()
  window.addEventListener('hashchange', change)
  window.addEventListener('keydown', keys)
})
onUnmounted(() => {
  window.removeEventListener('hashchange', change)
  window.removeEventListener('keydown', keys)
})
watch(
  () => state.settings.dense,
  (val) => document.body.classList.toggle('dense', val),
)
</script>
<template>
  <div v-if="error" class="empty">{{ error }}<button class="btn" @click="retry">다시 불러오기</button></div>
  <div v-else-if="loading" class="empty">예시를 불러오고 있습니다.</div>
  <div v-else class="shell" :class="{ collapsed, mobile }">
    <button v-if="mobile" class="scrim" aria-label="메뉴 닫기" @click="close"></button>
    <aside>
      <button class="brand" @click="navigate('home')">
        <img :src="mark" alt="" class="logo" />TADA <small>DEMO</small>
      </button>
      <nav>
        <button v-for="[path, name, icon] in nav" :key="path" :class="{ active: id === path }" @click="navigate(path)">
          <component :is="icon" />{{ name }}
        </button>
      </nav>
      <div class="navtitle"><Star />즐겨찾기</div>
      <nav class="stars">
        <button v-for="d in pinned" :key="d.id" :class="[d.kind, { active: id === d.id }]" @click="navigate(d.id)">
          <component :is="kinds[d.kind].icon" />{{ d.name }}
        </button>
      </nav>
      <div class="bottom">
        <button @click="open('reset')"><RotateCcw />데모 초기화</button>
        <div class="local">
          <Monitor />
          <div>
            로컬 데모<small>{{ offline ? '저장 실패 · 현재 탭에서만 유지' : '이 브라우저에 자동 저장' }}</small>
          </div>
        </div>
      </div>
    </aside>
    <main>
      <header>
        <button aria-label="사이드바 접기 / 펼치기" class="icon desk" @click="collapsed = !collapsed">
          <PanelLeft />
        </button>
        <button class="icon phone" aria-label="메뉴 열기" @click="mobile = true"><Menu /></button>
        <button class="brand compact" @click="navigate('home')">
          <img :src="mark" alt="" class="logo" />TADA <small>DEMO</small>
        </button>
        <div class="crumb">
          <button @click="navigate('home')">로컬 작업 공간</button><ChevronRight /><b>{{ title }}</b>
        </div>
        <button class="finder" aria-label="검색" @click="open('find')">
          <Search /><span>기능 · 데이터셋</span><kbd>⌘ K</kbd>
        </button>
        <button class="icon" aria-label="데모 사용법" @click="open('help')"><CircleHelp /></button>
      </header>
      <div class="content">
        <p v-if="offline" class="warn">브라우저 저장소를 사용할 수 없어 새로고침하면 변경 내용이 사라질 수 있습니다.</p>
        <template v-if="id === 'home' || id === 'sets'">
          <div class="heading">
            <h1>{{ id === 'sets' ? '데이터셋' : '작업 공간' }}</h1>
            <button class="primary" @click="open('new')"><Plus />새 작업</button>
          </div>
          <section class="hero" v-if="id === 'home'">
            <div>
              <strong
                ><History />{{
                  state.events.some((e) => e.key === current.id && e.before && !e.undone)
                    ? '연습 이어서 하기'
                    : '예시 데이터 · 수정 전'
                }}</strong
              >
              <h2>{{ current.name }}</h2>
              <p>{{ recentReport.label }} · {{ recentReport.impact }}</p>
              <button class="primary" @click="go(current.id)">진단 결과 보기<ArrowRight /></button>
              <button class="text quick" @click="go(current.id + '/data')">데이터 열기</button>
            </div>
            <img :src="art" alt="" />
          </section>
          <div class="sectionTitle">
            <h2>
              {{ id === 'sets' ? '전체 데이터셋' : '내 데이터셋' }} <span>{{ table.length }}</span>
            </h2>
            <label class="filter"
              ><Filter />{{ kinds[type]?.name || '전체 유형' }}<ChevronDown /><select
                v-model="type"
                aria-label="데이터셋 유형"
              >
                <option value="">전체 유형</option>
                <option v-for="(k, key) in kinds" :key="key" :value="key">{{ k.name }}</option>
              </select></label
            >
          </div>
          <label class="input" v-if="id === 'sets'"
            ><Search /><input placeholder="데이터셋 이름으로 검색" v-model="term"
          /></label>
          <div class="table panel">
            <div class="row labels">
              <span>데이터셋 이름</span><span>유형</span><span>데이터 규모</span><span>먼저 확인할 항목</span
              ><span>바로가기</span>
            </div>
            <div
              v-for="{ d, info } in table.slice(0, id === 'home' ? 4 : undefined)"
              :key="d.id"
              class="row clickable"
              :class="d.kind"
              @click="go(d.id)"
            >
              <b
                ><i class="tile"><component :is="kinds[d.kind].icon" /></i
                ><button @click.stop="go(d.id)">{{ d.name }}</button></b
              ><span class="kind">{{ kinds[d.kind].name }}</span
              ><span class="size"
                >{{ d.kind === 'search' ? '데이터' : kinds[d.kind].unit }} {{ fmt(info.count)
                }}{{ d.kind === 'search' ? '행' : '건' }}</span
              >
              <span class="badge" :class="{ green: info.level === '완료', amber: info.level === '우선' }">{{
                info.label
              }}</span>
              <button class="next" @click.stop="go(d.id + '/' + info.path)">{{ info.action }}<ArrowRight /></button>
            </div>
            <div v-if="!table.length" class="empty">
              일치하는 데이터셋이 없습니다.<button
                class="btn"
                @click="
                  () => {
                    term = ''
                    type = ''
                  }
                "
              >
                검색 초기화
              </button>
            </div>
            <button v-if="id === 'home' && table.length > 4" class="more" @click="go('sets')">
              데이터셋 {{ table.length }}개 모두 보기<ChevronRight />
            </button>
          </div>
          <template v-if="id === 'home'"
            ><div class="sectionTitle">
              <h2>최근 작업</h2>
              <button class="text" @click="go('log')">전체 보기<ChevronRight /></button>
            </div>
            <Events :limit="3"
          /></template>
        </template>
        <template v-else-if="id === 'log'"
          ><div class="heading"><h1>작업 기록</h1></div>
          <Events
        /></template>
        <Transfer v-else-if="id === 'new'" :key="route" /><Tools v-else-if="!dataset" :key="id" />
        <template v-else>
          <div class="line breadcrumb">
            <button class="text" @click="go('sets')"><ArrowLeft />데이터셋</button
            ><span class="muted">{{ kinds[kind].name }} · {{ counts.join(' · ') }}</span>
          </div>
          <div class="heading" :class="kind">
            <h1>
              <i class="tile"><component :is="kinds[kind].icon" /></i>{{ dataset.name
              }}<button class="icon" aria-label="즐겨찾기 변경" @click="togglePin">
                <Star
                  :fill="state.pinned.includes(id) ? '#f5b833' : 'none'"
                  :color="state.pinned.includes(id) ? '#efa924' : 'currentColor'"
                />
              </button>
            </h1>
            <div class="cluster">
              <button class="btn" @click="jump('imports')"><Plus />데이터 추가</button
              ><button class="btn" :aria-current="view === 'ai' ? 'page' : undefined" @click="jump('ai')">
                <Sparkles />TADA 에이전트</button
              ><button class="btn" :aria-current="view === 'export' ? 'page' : undefined" @click="jump('export')">
                <Download />내보내기
              </button>
            </div>
          </div>
          <div class="tabs dataset-tabs" aria-label="데이터셋 작업">
            <button
              v-for="t in Object.keys(menu).filter((k) => k !== 'export')"
              :key="t"
              :class="{ chosen: parent === t }"
              :aria-current="parent === t ? 'page' : undefined"
              @click="jump(t)"
            >
              {{ tabs[t] }}
            </button>
          </div>
          <div v-if="['data', 'models'].includes(parent) || (parent === 'overview' && !atDiagnosis)" class="subtabs">
            <button
              v-for="t in [parent, ...menu[parent].filter((k) => k !== 'diagnosis')]"
              :key="t"
              :aria-pressed="view === t"
              @click="jump(t)"
            >
              {{ { data: '전체 목록', models: '버전' }[t] || tabs[t] }}{{ t === 'trash' ? ' ' + trash.length : '' }}
            </button>
          </div>
          <SearchGuide v-if="kind === 'search' && ['queries', 'negative'].includes(view)" :key="id" />
          <Events v-if="view === 'history'" local />
          <Diagnosis v-else-if="atDiagnosis || view === 'review'" :result="currentDiagnosis" :key="route" />
          <component v-else :is="screen" :key="route" />
          <div class="line foot" v-if="!atDiagnosis">
            <button v-if="parent !== 'review'" class="text" @click="jump('overview')"><ArrowLeft />진단 결과로</button>
            <button class="text" @click="jump('trash')"><Trash2 />휴지통 {{ trash.length }}</button
            ><button v-if="lastChange" class="btn" @click="undo(lastChange)">
              <Undo2 />최근 변경 되돌리기 <kbd>Z</kbd>
            </button>
          </div>
        </template>
      </div>
    </main>
  </div>
  <dialog ref="dialog" @cancel="close" @click.self="close">
    <section class="box">
      <div class="line">
        <h2>
          {{
            {
              find: '작업 찾기',
              new: '어떤 데이터를 다룰까요?',
              help: 'TADA Demo 사용법',
              reset: '데모를 초기화할까요?',
            }[modal]
          }}
        </h2>
        <button aria-label="닫기" class="icon" @click="close"><X /></button>
      </div>
      <template v-if="modal === 'find'">
        <label class="input"
          ><Search /><input
            placeholder="기능 또는 데이터셋 검색"
            v-model="query"
            @keydown.enter="commands.length && navigate(commands[0].path)"
        /></label>
        <button class="option" v-for="c in commands" :key="c.path" @click="navigate(c.path)">
          <div>
            <b>{{ c.name }}</b
            ><small>{{ c.detail }}</small>
          </div>
          <ChevronRight />
        </button>
        <p v-if="!commands.length">검색 결과가 없습니다.</p></template
      >
      <template v-if="modal === 'new'"
        ><p>유형을 선택하면 파일과 필드를 확인한 뒤 가져옵니다.</p>
        <button v-for="(k, key) in kinds" :key="key" class="option" :class="key" @click="navigate('new/' + key)">
          <i class="tile"><component :is="k.icon" /></i>
          <div>
            <b>{{ k.name }}</b
            ><small>{{ k.hint }}</small>
          </div>
          <FileUp />
        </button>
        <button class="text" @click="navigate('sets')">기존 데이터셋에서 시작<ArrowRight /></button
      ></template>
      <template v-if="modal === 'reset'"
        ><p>데모에서 추가한 데이터, 기록과 설정을 모두 지웁니다. 실제 TADA 데이터는 유지됩니다.</p>
        <div class="actions">
          <button class="btn" @click="close">취소</button><button class="primary" @click="reset">데모 초기화</button>
        </div></template
      >
      <template v-if="modal === 'help'"
        ><p>
          예시 13종과 직접 가져온 파일은 이 브라우저에서만 처리됩니다. 진단 후 직접 수정하거나 TADA 에이전트에서 전체 자동
          처리를 실행할 수 있습니다.
        </p>
        <h3>빠른 이동</h3>
        <p>⌘ K로 화면 찾기 · ⌘ J로 전체 TADA 에이전트 열기 · Z로 최근 변경 복원</p>
        <h3>시뮬레이션 범위</h3>
        <p>에이전트 제안, 의미 지도, 학습, 모델 성능, 서빙과 배포는 예시입니다. 실제 API를 호출하지 않습니다.</p>
        <p>
          전체 서버 기능은 <a href="/" target="_blank" rel="noopener">TADA 작업 공간</a>에서 사용할 수 있습니다.
          데모 변경은 옮겨지지 않습니다.
        </p>
        <button class="primary wide" @click="open('new')">새 작업<ArrowRight /></button
      ></template>
    </section>
  </dialog>
  <div class="toast" v-if="notice" role="status">
    <Check />{{ notice.text }}<button v-if="canUndo(notice.event)" @click="undo(notice.event)">되돌리기</button
    ><button aria-label="알림 닫기" @click="notice = null"><X /></button>
  </div>
</template>
