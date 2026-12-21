<!-- 데이터셋 전체를 한 번에 처리한다. 실행 전에는 원본에 쓰지 않는다. -->
<script setup>
import { computed, ref, onBeforeUnmount } from 'vue'
import { ArrowLeft, ArrowRight, Check, ChevronRight, CircleCheck, History, Sparkles, Undo2, X } from '@lucide/vue'
import { active, canUndo, fmt, go, id, jump, kind, plan, route, stamp, state, undo, update } from './store'
import SearchPurpose from './SearchPurpose.vue'
import { helperPlan, helperRun } from './helper'
const disabled = ref([])
const pathId = Number(route.value.split('/')[2])
const latest = () => state.events.find((e) => e.key === id.value && !e.undone && (e.before || e.imported))
const selectedId = ref(pathId)
const saved = computed(() => state.events.find((e) => e.id === selectedId.value && e.key === id.value && e.helper))
const currentResult = computed(() => saved.value && !saved.value.undone && latest()?.id === saved.value.id)
const minimize = ref(false)
const options = computed(() => ({
  minimize: minimize.value,
  kind: kind.value,
  code: id.value,
  settings: state.settings,
  plan: plan.value,
}))
const preview = computed(() => helperPlan(active.value, options.value, disabled.value))
const report = computed(() => saved.value?.helper || preview.value.summary)
const enabled = computed(() => report.value.steps.filter((s) => s.selected && s.n))
const repeats = computed(() => enabled.value.find((s) => s.key === 'repeats'))
const useful = (s) => s.n || s.note
const running = ref(false),
  completed = ref(0),
  stopped = ref('')
const allSteps = ref(false)
const displayed = computed(() => report.value.steps.filter((s) => allSteps.value || useful(s)))
const noChanges = computed(() => !report.value.changed)
const guidance = computed(() => report.value.after.search)
const nextAction = computed(() => {
  const info = guidance.value
  if (!info || !active.value.length) return
  if (info.purpose === 'index') return ['export/index', '색인용 문서 내보내기']
  if (info.purpose === 'evaluate' && info.counts[2]) return ['export/evaluate', '평가 파일 확인']
  if (!info.counts.some(Boolean)) return ['overview', '질문과 정답 확인']
  if (info.purpose === 'train' && !info.blockers.length) return ['training', '학습 계획 확인']
  if ((!info.counts[2] && !plan.value.roles) || info.blockers.some((b) => b.includes('겹치는')))
    return ['splits', '추천 분할 미리보기']
  return ['training', '학습 조건 확인']
})
const nextStep = computed(() => report.value.steps[completed.value])
const inactive = computed(() => report.value.steps.filter((s) => !useful(s)).length)
const isDone = (s) => !!saved.value || report.value.steps.indexOf(s) < completed.value
const glossary = {
  search: '문서 정리부터 질문 생성, 오답 연결, 평가 분할까지',
  evaluate: '문서 정리와 질문 준비까지',
  classify: '중복 정리부터 라벨과 짧은 문장 검토까지',
  chat: '대화 구조와 개인정보부터 응답과 선호 쌍까지',
  judge: '도구 호출 형식부터 미판정 실행의 채점까지',
}
function toggle(key) {
  disabled.value = disabled.value.includes(key) ? disabled.value.filter((k) => k !== key) : [...disabled.value, key]
}
function reset() {
  if (pathId) jump('ai')
  selectedId.value = null
  disabled.value = []
  stopped.value = ''
  completed.value = 0
  allSteps.value = false
}
let frame
function stop() {
  cancelAnimationFrame(frame)
  running.value = false
  completed.value = 0
  stopped.value = '중지했습니다. 데이터는 변경되지 않았습니다.'
}
onBeforeUnmount(() => cancelAnimationFrame(frame))
function start() {
  if (running.value || saved.value || noChanges.value) return
  const initial = active.value
  const page = route.value
  const run = helperRun(initial, options.value, disabled.value)
  running.value = true
  stopped.value = ''
  completed.value = 0
  function advance() {
    try {
      if (page !== route.value || initial !== active.value) return stop()
      const result = run.next()
      if (!result.done) {
        completed.value++
        frame = requestAnimationFrame(advance)
        return
      }
      const { items, summary } = result.value
      if (!items.length) return stop()
      const ev = update('TADA 에이전트 · ' + fmt(items.length) + '행 변경', items, { helper: summary })
      selectedId.value = ev.id
      running.value = false
      jump('ai/' + ev.id)
    } catch {
      stop()
      stopped.value = '자동 처리를 완료할 수 없습니다. 입력 데이터와 설정을 확인하세요.'
    }
  }
  frame = requestAnimationFrame(advance)
}
</script>
<template>
  <div class="assistant">
    <div class="line toolbar">
      <button class="text" @click="jump('overview')"><ArrowLeft />진단으로 돌아가기</button>
      <button class="text" @click="jump('review')">개별 수정 및 검토<ChevronRight /></button>
    </div>
    <SearchPurpose v-if="kind === 'search' && !saved" :disabled="running" />
    <section class="panel overview">
      <div class="intro">
        <div class="line">
          <h2><Sparkles /> TADA 에이전트</h2>
          <span class="badge">로컬 데모 · 모의 실행</span>
        </div>
        <template v-if="saved">
          <h3>{{ saved.undone ? '변경을 되돌렸습니다' : '자동 처리를 마쳤습니다' }}</h3>
          <p>
            {{ stamp(saved.id) }} 실행 · {{ enabled.length }}단계에서 {{ fmt(report.changed) }}행 변경
            <template v-if="report.trashed"> · 휴지통 이동 {{ fmt(report.trashed) }}행 포함</template>
          </p>
          <small v-if="!currentResult">아래 수치는 실행 당시의 기록입니다. 현재 상태는 진단에서 확인하세요.</small>
        </template>
        <template v-else-if="running">
          <h3 role="status">{{ nextStep?.title || '변경 사항 저장' }} · {{ completed }} / {{ report.steps.length }}</h3>
          <progress :value="completed" :max="report.steps.length" />
          <small>이 화면을 벗어나면 중지합니다. 모든 단계가 끝날 때 한 번에 저장합니다.</small>
        </template>
        <template v-else>
          <h3>{{ fmt(active.length) }}행 전체 검사 · {{ fmt(report.changed) }}행 변경 예정</h3>
          <p>
            {{
              guidance?.purpose === 'index'
                ? '문서만 정리하고 질문 생성과 분할은 건너뜁니다.'
                : (glossary[guidance?.purpose] || glossary[kind]) + ' 순서대로 처리합니다.'
            }}
            실행 전에는 데이터가 바뀌지 않습니다.
          </p>
          <small v-if="report.trashed">변경 대상 중 {{ fmt(report.trashed) }}행은 휴지통으로 이동합니다.</small>
          <small v-if="repeats"
            >{{ fmt(repeats.n) }}행에서 반복 문구를 제거합니다. 출처와 저작권 문구가 포함될 수 있습니다.</small
          >
          <small v-if="report.retained">기존 판정·보류·거절 등 {{ fmt(report.retained) }}행의 결정은 유지합니다.</small>
          <small v-if="stopped" role="status">{{ stopped }}</small>
        </template>
        <template v-if="guidance && guidance.purpose === 'train'">
          <div
            v-if="
              !saved &&
              report.before.search.counts[2] &&
              !disabled.includes('splits') &&
              (minimize || report.steps.some((s) => s.key === 'splits' && s.n))
            "
            class="cluster"
          >
            <label
              ><input type="radio" :disabled="running" v-model="minimize" :value="false" /> 기존 평가 질문 보호</label
            >
            <label><input type="radio" :disabled="running" v-model="minimize" :value="true" /> 이동 최소화</label>
          </div>
          <p class="projection">
            <b>{{ saved ? '실행 당시 학습 계획' : '처리 후 예상' }}</b>
            <span v-for="(label, i) in ['학습', '검증', '평가']" :key="label"
              >{{ label }} {{ fmt(report.before.search.counts[i]) }} → <b>{{ fmt(guidance.counts[i]) }}건</b></span
            >
          </p>
          <small v-if="report.before.search.counts[2] && report.before.search.counts[2] !== guidance.counts[2]"
            >평가 질문 구성이 바뀌면 기존 점수와 직접 비교하기 어렵습니다.</small
          >
          <small v-if="guidance.syntheticEval">평가 질문이 모두 AI 예시입니다. 실제 검색 기록으로도 확인하세요.</small>
          <small v-if="guidance.dropped"
            >용도가 겹치거나 평가에 배정된 AI 질문 {{ fmt(guidance.dropped) }}건을 제외합니다.</small
          >
          <small v-if="guidance.blockers.length">{{ guidance.blockers.join(' ') }}</small>
          <button
            class="text purple"
            v-if="!saved && !running && report.before.search.counts.some(Boolean)"
            @click="jump('splits')"
          >
            현재 분할 비교와 직접 설정<ChevronRight />
          </button>
        </template>
      </div>
      <div class="run-actions">
        <button
          v-if="nextAction && (currentResult || (!saved && noChanges && !running))"
          class="primary"
          @click="jump(nextAction[0])"
        >
          {{ nextAction[1] }}<ArrowRight />
        </button>
        <template v-if="saved">
          <button v-if="canUndo(saved)" class="btn" @click="undo(saved)"><Undo2 />이번 실행 전체 되돌리기</button>
          <button v-else-if="!saved.undone" class="text" @click="jump('history')">
            이후 변경부터 되돌리기<ChevronRight />
          </button>
          <button :class="saved.undone ? 'primary' : 'text'" @click="reset">현재 데이터 다시 검사</button>
        </template>
        <button v-else-if="running" class="btn" @click="stop"><X />중지</button>
        <button v-else-if="!active.length" class="primary" @click="jump('imports')">데이터 추가<ArrowRight /></button>
        <template v-else>
          <button class="primary" v-if="!noChanges || !nextAction" :disabled="noChanges" @click="start">
            <Sparkles />{{
              noChanges ? '자동 처리할 변경 없음' : disabled.length ? '선택한 단계 자동 처리' : '전체 자동 처리'
            }}
          </button>
          <small>{{ noChanges ? '자동 처리할 변경이 없습니다.' : '실행 후 한 번에 되돌릴 수 있습니다.' }}</small>
        </template>
      </div>
    </section>
    <div class="layout">
      <section class="panel">
        <div class="line head">
          <h2>{{ saved ? '처리 내역' : '처리 순서' }}</h2>
          <button v-if="disabled.length && !saved && !running" class="text purple" @click="disabled = []">
            전체 선택
          </button>
          <span v-else class="muted">{{ enabled.length }}단계 {{ saved ? '적용' : '변경' }}</span>
        </div>
        <div class="inset" v-if="!displayed.length">현재 자동으로 처리할 항목이 없습니다.</div>
        <div
          v-for="s in displayed"
          :key="s.key"
          class="step"
          :class="{ skip: !s.selected, working: running && s === nextStep }"
        >
          <CircleCheck v-if="isDone(s) && s.n && s.selected" class="done" />
          <input
            v-else-if="!saved && s.n"
            type="checkbox"
            :aria-label="s.title"
            :disabled="running"
            :checked="s.selected"
            @change="toggle(s.key)"
          />
          <Check v-else class="muted" />
          <div class="step-info">
            <div class="line">
              <b>{{ s.title }}</b>
              <b :class="s.n && s.selected ? 'purple' : 'muted'">{{
                !s.selected ? '제외' : s.n ? fmt(s.n) + '행' : s.note ? '확인 필요' : '대상 없음'
              }}</b>
            </div>
            <small>{{ s.description }}</small>
            <small class="note" v-if="s.note && s.selected">{{ s.note }}</small>
            <details v-if="s.selected && s.samples?.length && !running">
              <summary>{{ saved ? '처리 예시' : '변경 예시' }}</summary>
              <div v-for="(sample, i) in s.samples" :key="i" class="sample-line">{{ sample }}</div>
            </details>
          </div>
        </div>
        <button class="more" v-if="inactive" @click="allSteps = !allSteps">
          {{ allSteps ? '대상 없는 단계 접기' : '대상 없는 ' + inactive + '단계 보기' }}
        </button>
      </section>
      <div class="side">
        <section class="panel inset">
          <div class="line">
            <h2>{{ saved ? '처리 결과' : '예상 결과' }}</h2>
            <small>처리 전 → 후</small>
          </div>
          <div class="line metric-row" v-for="([name, n], i) in report.before.metrics" :key="name">
            <span>{{ name }}</span
            ><span
              >{{ fmt(n) }}<ArrowRight /><b>{{ fmt(report.after.metrics[i][1]) }}</b></span
            >
          </div>
          <small>여러 단계를 거친 행은 변경 건수에 한 번만 포함됩니다.</small>
        </section>
        <section class="panel inset">
          <h2>{{ saved ? '남은 작업' : '처리 후 남을 작업' }}</h2>
          <template v-if="report.after.open.length">
            <template v-for="c in report.after.open" :key="c.path">
              <button v-if="currentResult || (!saved && noChanges)" class="line remaining" @click="jump(c.path)">
                <span>{{ c.title }}</span
                ><span>{{ c.value }}<ChevronRight /></span>
              </button>
              <div v-else class="line remaining">
                <span>{{ c.title }}</span
                ><b>{{ c.value }}</b>
              </div>
            </template>
          </template>
          <p v-else>
            {{ active.length ? '현재 데모 검사 기준으로 남은 항목이 없습니다.' : '먼저 데이터를 추가하세요.' }}
          </p>
          <button
            class="text"
            v-if="!state.settings.llm || !state.settings.embed || !state.settings.judge"
            @click="go('settings')"
          >
            모델 설정<ChevronRight />
          </button>
          <button class="text purple" v-if="!saved && latest()?.helper" @click="jump('ai/' + latest().id)">
            최근 처리 결과<ChevronRight />
          </button>
          <button class="text purple" v-if="saved" @click="jump('overview')">현재 진단 보기<ArrowRight /></button>
        </section>
        <button class="text" @click="jump('history')"><History />변경 이력</button>
      </div>
    </div>
  </div>
</template>
<style scoped>
.intro .cluster label {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  min-height: 30px;
  cursor: pointer;
}
.intro .cluster input {
  margin: 0;
}
.projection {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 15px;
  font-variant-numeric: tabular-nums;
}
.projection span {
  white-space: nowrap;
}
.toolbar {
  margin: -8px 0 12px;
}
.overview {
  padding: 24px;
  display: flex;
  gap: 18px;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
}
.intro {
  flex: 1 1 360px;
}
.intro .line {
  justify-content: flex-start;
  gap: 10px;
}
.intro h2 {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 16px;
  color: var(--purple);
}
.intro h3 {
  font-size: 22px;
  margin: 14px 0 6px;
  letter-spacing: -0.035em;
}
.intro p {
  margin-bottom: 0;
}
.run-actions {
  display: grid;
  gap: 6px;
  justify-items: center;
}
.run-actions .primary {
  min-height: 44px;
  min-width: 180px;
}
.run-actions small {
  font-size: 12px;
}
.head,
.step {
  padding: 17px 22px;
}
.head h2,
.side h2 {
  font-size: 17px;
}
.step {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  border-top: 1px solid var(--line);
}
.step-info {
  flex: 1;
  min-width: 0;
}
.step .line {
  gap: 4px;
}
.step input,
.step > svg {
  margin: 1px 0 0;
  flex: none;
  width: 17px;
  height: 17px;
}
.step input {
  cursor: pointer;
}
.step details {
  margin: 6px 0 0;
}
.step summary {
  margin: 0;
  font-size: 13px;
}
.step .note {
  color: #935011;
}
.sample-line {
  font-size: 13px;
  padding: 6px 9px;
  background: var(--bg);
  margin-top: 4px;
  line-height: 1.5;
}
.step.skip b,
.step.skip small {
  color: var(--mid);
}
.working {
  background: #f5f3ff;
}
.done {
  color: #09846a;
}
.side {
  display: grid;
  gap: 16px;
}
.side h2 {
  margin-bottom: 8px;
}
.side .line small {
  margin-top: 0;
  align-self: flex-start;
}
.metric-row,
.remaining {
  padding: 11px 0;
  font-size: 14px;
}
.metric-row + .metric-row,
.remaining + .remaining {
  border-top: 1px solid var(--line);
}
.metric-row span:last-child,
.remaining span:last-child {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  color: var(--mid);
  font-variant-numeric: tabular-nums;
}
.metric-row svg,
.remaining svg {
  width: 14px;
  height: 14px;
}
.metric-row b {
  min-width: 30px;
  text-align: right;
}
.remaining {
  width: 100%;
  text-align: left;
  gap: 6px;
}
.side p {
  margin: 10px 0 0;
}
@media (max-width: 42rem) {
  .overview,
  .step,
  .head {
    padding: 16px;
  }
  .intro h3 {
    font-size: 19px;
  }
  .run-actions,
  .run-actions .primary {
    width: 100%;
  }
  .layout {
    display: flex;
    flex-direction: column;
  }
  .layout > * {
    width: 100%;
  }
  .side {
    gap: 10px;
  }
}
</style>
