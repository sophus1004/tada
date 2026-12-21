<!-- 비용이 발생하지 않는 학습 · 평가 · 서빙 인터랙션 -->
<script setup>
import { ref, computed, onUnmounted } from 'vue'
import { Play, ChevronRight, TriangleAlert, GitBranch, Monitor } from '@lucide/vue'
import { kind, active, report, plan as p, state, id, jump, fmt, replace, record, view, splitNames } from './store'
import { searchBases, trainSplit, conflictingAnswer } from './searchFlow'
import { trainingReadiness } from './readiness'
const retrieval = kind.value === 'search'
const bases = retrieval ? searchBases : ['KLUE-RoBERTa', 'KoELECTRA', 'KcBERT']
const metric = retrieval ? 'Recall@10' : 'Macro F1'
const status = computed(() => (retrieval ? trainingReadiness(active.value, p.value) : null))
const ready = computed(() => status.value?.ready ?? active.value)
const training = computed(() => status.value?.training ?? ready.value.filter((r) => trainSplit(r, p.value.validation)))
const test = computed(() => status.value?.test ?? ready.value.filter((r) => r.split === 'test'))
const validation = computed(() => status.value?.validation ?? [])
const datasetLeaks = computed(() => status.value?.allLeaks ?? report.value.leaks)
const leaks = computed(
  () =>
    status.value?.leaks ??
    datasetLeaks.value.filter(
      (g) => g.some((x) => test.value.includes(x)) && g.some((x) => training.value.includes(x)),
    ),
)
const prepareAction = computed(() => {
  const info = status.value
  if (info.leaks.length) return ['splits', '겹치는 질문 함께 나누기']
  if (info.documents < 2) return ['imports', '문서 추가']
  if (p.value.mode === '리랭커' && active.value.some(conflictingAnswer)) return ['data/wrong', '정답과 같은 오답 확인']
  if (p.value.mode === '리랭커' && info.ready.length < info.questions) return ['negative', '오답 연결']
  if (info.questions < 21) {
    if (state.settings.llm && report.value.ai.length) return ['ai', 'TADA 에이전트로 질문과 분할 준비']
    if (active.value.some((row) => !row.text.trim())) return ['data/no-answer', '정답 입력']
    if (info.questions < active.value.length) return ['data/no-query', '질문 직접 입력']
    return ['imports', '데이터 추가']
  }
  return ['splits', '추천 분할 미리보기']
})
function changeMode(mode) {
  p.value.mode = mode
  p.value.model = mode === '리랭커' ? bases[2] : bases[0]
}
function assignRole(split, role) {
  p.value.roles = { ...status.value.roles, [split]: role }
}
const allLeaks = ref(false),
  drawer = ref(),
  confirm = ref(),
  progress = ref(0),
  running = ref(false)
const versions = computed(
  () =>
    state.versions[id.value] || [
      { name: 'v2', base: bases[0], value: retrieval ? 87.1 : 91.4, detail: '예시 · 3 epoch', loaded: false },
      { name: 'v1', base: bases[1], value: retrieval ? 82.7 : 88.3, detail: '예시 · 2 epoch', loaded: false },
    ],
)
const memory = computed(() => (1.2 + (p.value.batch * p.value.limit) / 4096).toFixed(1))
// 시간 제한 없음은 0으로 저장한다. 입력 중인 빈칸과 잘못된 값은 초안에 덮어쓰지 않는다.
const minutes = ref(p.value.time ? String(p.value.time) : '')
const invalidTime = ref(false)
const timeLabel = computed(() => {
  if (invalidTime.value) return '입력 확인 필요'
  return p.value.time ? fmt(p.value.time) + '분' : '제한 없음'
})
function chooseTime(value) {
  minutes.value = value ? String(value) : ''
  invalidTime.value = false
  p.value.time = value
}
function editTime(text) {
  minutes.value = text
  const value = Number(text)
  invalidTime.value = !/^\d+$/.test(text.trim()) || value < 1 || value > 1440
  if (!invalidTime.value) p.value.time = value
}
let timer
function change(list, text) {
  replace('versions', { ...state.versions, [id.value]: list }, text)
}
function start() {
  if (invalidTime.value || running.value || !training.value.length) return
  confirm.value.close()
  const snapshot = {
      ...p.value,
      ...(retrieval && { roles: { ...status.value.roles }, syntheticEval: status.value.syntheticEval }),
    },
    count = training.value.length
  progress.value = 0
  running.value = true
  timer = setInterval(() => {
    progress.value += 10
    if (progress.value < 100) return
    stop(false)
    const name = 'v' + (versions.value.length + 1)
    change(
      [
        {
          name,
          base: snapshot.model,
          value: retrieval ? 87.6 : 92.3,
          detail: fmt(count) + '건 · ' + (snapshot.time ? fmt(snapshot.time) + '분 설정' : '시간 제한 없음'),
          loaded: false,
          snapshot,
        },
        ...versions.value,
      ],
      name + ' 학습 시뮬레이션 완료',
    )
    jump('models')
  }, 260)
}
function stop(log = true) {
  clearInterval(timer)
  running.value = false
  if (log) record('학습 시뮬레이션 중단')
}
onUnmounted(() => {
  if (running.value) stop()
})
const selected = ref(0),
  input = ref(''),
  result = ref(''),
  evaluated = ref(false),
  show = ref('test')
function testInput() {
  const terms = input.value.trim().split(/\s+/)
  const score = (x) => terms.filter((t) => x.text.includes(t)).length
  const row = [...active.value].sort((a, b) => score(b) - score(a))[0]
  result.value = !row || !score(row) ? '일치하는 단어가 없습니다.' : retrieval ? row.text.slice(0, 300) : row.label
  record(versions.value[selected.value].name + ' 입력 시험 · 예시')
}
function load(v) {
  change(
    versions.value.map((x) => (x === v ? { ...x, loaded: !x.loaded } : x)),
    v.name + (v.loaded ? ' 서빙 중단' : ' 서빙 시작') + ' · 시뮬레이션',
  )
}
</script>
<template>
  <template v-if="view === 'training'">
    <section v-if="retrieval" class="panel preparation" aria-live="polite">
      <div class="line">
        <h2>검색 학습 전 점검</h2>
        <span :class="['badge', status.blockers.length || status.syntheticEval ? 'amber' : 'green']">{{
          p.mode === '리랭커'
            ? '데모 전용'
            : status.blockers.length
              ? '데이터 준비 필요'
              : status.syntheticEval
                ? '합성 평가만 가능'
                : '최소 수량 충족'
        }}</span>
      </div>
      <div class="cluster requirements">
        <span
          >문서 <b>{{ fmt(status.documents) }}</b> / 최소 2개</span
        >
        <span
          >학습 질문 <b>{{ fmt(training.length) }}</b> / 최소 20건</span
        >
        <span
          >평가 질문 <b>{{ fmt(test.length) }}</b> / 최소 1건</span
        >
      </div>
      <template v-if="status.blockers.length">
        <p>{{ status.blockers.join(' ') }}</p>
        <div class="cluster" v-if="!running">
          <button class="primary" v-if="p.mode === '리랭커'" @click="changeMode('임베딩')">임베딩으로 전환</button>
          <button
            :class="p.mode === '리랭커' ? 'btn' : 'primary'"
            v-if="p.mode !== '리랭커' || status.blockers.length > 1"
            @click="jump(prepareAction[0])"
          >
            {{ prepareAction[1] }}<ChevronRight />
          </button>
          <button class="btn" v-if="p.roles" @click="delete p.roles">분할 용도 초기화</button>
          <button class="text" @click="jump('overview')">진단으로 돌아가기</button>
        </div>
      </template>
      <small v-if="status.syntheticEval" class="notice"
        >합성 평가 {{ fmt(status.syntheticEval) }}건 · 모든 질문이 AI 예시입니다. 실제 사용자 질문에 대한 성능은 별도
        확인이 필요합니다.</small
      >
      <small v-if="status.dropped" class="notice"
        >평가용이거나 다른 용도의 질문과 겹치는 AI 질문 {{ fmt(status.dropped) }}건 제외</small
      >
    </section>
    <div class="layout">
      <section class="panel box">
        <div class="line">
          <h2>학습 계획</h2>
          <span v-if="invalidTime" class="badge amber">시간 입력 확인</span>
          <span v-else class="badge green">초안 자동 저장</span>
        </div>
        <fieldset :disabled="running" class="form">
          <label v-if="retrieval"
            >학습 목적<select :value="p.mode" @change="changeMode($event.target.value)">
              <option>임베딩</option>
              <option value="리랭커">리랭커 · 데모 전용</option>
            </select></label
          >
          <label
            >기반 모델<select v-model="p.model">
              <option
                v-for="m in bases.filter((_, i) => !retrieval || (p.mode === '리랭커' ? i === 2 : i !== 2))"
                :key="m"
              >
                {{ m }}
              </option>
            </select></label
          >
          <div class="time-limit">
            <label for="training-minutes">학습 시간 제한{{ retrieval ? ' · 데모 전용' : '' }}</label>
            <div class="time-controls">
              <div class="minutes">
                <input
                  id="training-minutes"
                  inputmode="numeric"
                  placeholder="직접 입력"
                  :value="minutes"
                  :aria-invalid="invalidTime"
                  aria-describedby="minutes-hint"
                  @input="editTime($event.target.value)"
                />
                <span>분</span>
              </div>
              <div class="seg" role="group" aria-label="학습 시간 빠른 선택">
                <button
                  v-for="n in [10, 30, 60, 0]"
                  :key="n"
                  :aria-pressed="!invalidTime && p.time === n"
                  @click="chooseTime(n)"
                >
                  {{ n ? n + '분' : '제한 없음' }}
                </button>
              </div>
            </div>
            <small id="minutes-hint" aria-live="polite" :class="{ 'time-error': invalidTime }">
              <template v-if="invalidTime">1~1,440 사이의 정수를 입력하거나 제한 없음을 선택하세요.</template>
              <template v-else-if="!p.time">시간 제한 없이 성능이 더 이상 개선되지 않으면 종료합니다.</template>
              <template v-else>1~1,440분까지 직접 입력할 수 있습니다.</template>
            </small>
          </div>
          <b>원본 분할과 이번 용도</b>
          <div v-for="(name, k) in splitNames" :key="k" class="split">
            <b>{{ name }}</b
            >{{ fmt(ready.filter((x) => x.split === k).length) }}건
            <select
              v-if="retrieval"
              :value="status.roles[k]"
              :aria-label="name + ' 분할의 이번 용도'"
              @change="assignRole(k, $event.target.value)"
            >
              <option value="train">학습</option>
              <option value="validation">검증</option>
              <option value="test">평가</option>
              <option value="none">안 씀</option>
            </select>
            <select aria-label="검증용 문장 사용 방식" v-else-if="k === 'validation'" v-model="p.validation">
              <option :value="true">학습에 포함</option>
              <option :value="false">안 씀</option></select
            ><span v-else>{{ k === 'test' ? '평가' : '학습' }}</span>
          </div>
          <template v-if="retrieval">
            <small
              >{{ p.mode === '리랭커' ? '질문과 정답, 오답이 있는 행' : '질문과 정답이 있는 행' }}만 집계합니다. 용도를
              바꿔도 원본 분할은 유지됩니다.</small
            >
            <small v-if="status.autoValidation"
              >별도 검증 질문이 없어 학습 데이터 중 약 10%를 묶음 단위로 검증에 배정한 예시입니다.</small
            >
            <button class="text" @click="jump('splits')">원본 분할 확인<ChevronRight /></button>
          </template>
          <small v-else>학습 데이터 안에서 교차 검증합니다.</small>
          <button class="option" :class="{ warn: leaks.length }" @click="drawer.showModal()">
            <TriangleAlert v-if="leaks.length" />이번 학습의 누수 {{ leaks.length }}묶음<ChevronRight />
          </button>
          <details>
            <summary>고급 설정 · 학습률, 배치, 반복, 장치</summary>
            <div class="form">
              <label
                v-for="[k, n, values] in [
                  ['lr', '학습률', ['자동', '1e-5', '2e-5', '5e-5']],
                  ['batch', '배치 크기', [4, 8, 16, 32]],
                  ['epochs', '에포크', [1, 2, 3, 5]],
                  ['limit', '최대 토큰', [128, 256, 512, 1024]],
                  ['rounds', retrieval ? '반복 학습 · 예시' : '반복 학습', [1, 2, 3]],
                  ['device', '실행 장치', ['자동', 'CPU', 'MPS']],
                ]"
                :key="k"
                >{{ n
                }}<select v-model="p[k]">
                  <option v-for="v in values" :key="v" :value="v">{{ v }}</option>
                </select></label
              >
            </div>
          </details>
        </fieldset>
      </section>
      <section class="panel box summary sticky">
        <h2>이번 실행 조건</h2>
        <div class="line">
          시간 제한<b>{{ timeLabel }}</b>
        </div>
        <div class="line">
          학습<b>{{ fmt(training.length) }}건</b>
        </div>
        <div class="line">
          평가<b>{{ fmt(test.length) }}건</b>
        </div>
        <div class="line" v-if="retrieval">
          검증<b>{{ fmt(validation.length) }}건</b>
        </div>
        <div class="line">
          {{ retrieval ? '미사용 행' : '미사용'
          }}<b>{{ fmt(active.length - training.length - test.length - validation.length) }}건</b>
        </div>
        <div class="line">
          예상 메모리<b>{{ memory }} GB</b>
        </div>
        <div class="line">
          장치<b>{{ p.device === '자동' ? state.settings.device : p.device }}</b>
        </div>
        <p>리소스와 성능은 예시입니다. 실행 중 이 화면을 벗어나면 시뮬레이션이 중단됩니다.</p>
        <template v-if="!training.length">
          <p v-if="retrieval">위 안내에 따라 학습 데이터를 준비해 주세요. 설정은 유지됩니다.</p>
          <p v-else>학습 조건에 맞는 데이터가 없습니다.</p>
          <button class="btn" v-if="!retrieval" @click="jump('splits')">데이터 준비</button></template
        >
        <template v-else-if="running"
          ><progress max="100" :value="progress" /><button class="btn wide" @click="stop()">
            중단 · {{ progress }}%
          </button></template
        >
        <button
          :class="status?.blockers.length ? 'btn wide' : 'primary wide'"
          v-else
          :disabled="invalidTime"
          @click="confirm.showModal()"
        >
          <Play />{{ status?.blockers.length ? '예시로만 실행 · ' + fmt(training.length) + '건' : '학습 시뮬레이션' }}
        </button>
      </section>
      <dialog ref="drawer" class="drawer" @click.self="drawer.close()">
        <div class="box">
          <div class="line">
            <h2>데이터 누수 확인</h2>
            <button class="btn" @click="drawer.close()">닫기</button>
          </div>
          <p>초안 유지 · {{ timeLabel }} · 학습 {{ fmt(training.length) }}건</p>
          <div class="seg">
            <button :aria-pressed="!allLeaks" @click="allLeaks = false">이번 학습 {{ leaks.length }}</button
            ><button :aria-pressed="allLeaks" @click="allLeaks = true">전체 {{ datasetLeaks.length }}</button>
          </div>
          <p v-if="!(allLeaks ? datasetLeaks : leaks).length">이 범위에서 서로 다른 용도에 걸치는 묶음이 없습니다.</p>
          <div class="entry" v-for="g in allLeaks ? datasetLeaks : leaks" :key="g[0].id">
            <div>
              <small v-if="retrieval">{{ g[0].query }}</small>
              {{ g[0].text.slice(0, 100)
              }}<small
                >{{ g.map((x) => splitNames[x.split]).join(' ↔ ') }} ·
                {{ leaks.includes(g) ? '영향 있음' : '이번 계획 제외' }}</small
              >
              <div v-if="retrieval" class="cluster">
                <button v-for="row in g" :key="row.id" class="text" @click="jump('data/' + row.id)">
                  #{{ row.id }} 수정
                </button>
              </div>
            </div>
          </div>
          <button class="btn wide" @click="jump('splits')">분할 수정</button>
        </div>
      </dialog>
      <dialog ref="confirm">
        <div class="box">
          <h2>학습 전 확인</h2>
          <p>{{ p.model }} · {{ fmt(training.length) }}건 · {{ p.time ? '최대 ' : '' }}{{ timeLabel }}</p>
          <p v-if="status?.blockers.length" class="notice">실제 학습 조건 미충족 · {{ status.blockers.join(' ') }}</p>
          <p v-if="leaks.length || report.conflicts.length">
            누수 {{ leaks.length }}묶음
            <template v-if="!retrieval">· 라벨 충돌 {{ report.conflicts.length }}묶음</template>
          </p>
          <p>기존 버전을 유지하고 시뮬레이션 결과를 새 예시 버전으로 저장합니다. 모델은 실제로 학습되지 않습니다.</p>
          <div class="actions">
            <button class="btn" @click="confirm.close()">계획 수정</button
            ><button class="primary" @click="start">시뮬레이션 실행</button>
          </div>
        </div>
      </dialog>
    </div>
  </template>
  <section v-else class="panel box">
    <div class="line">
      <h2>
        {{
          view === 'models' ? '학습한 버전' : { try: '모델 써 보기', serving: '모델 서빙', compare: '성능 비교' }[view]
        }}
      </h2>
      <span class="badge">시뮬레이션</span>
    </div>
    <p>표시된 성능은 고정된 예시 값입니다. 이 데모에서는 실제 모델 학습과 검색 성능 측정을 하지 않습니다.</p>
    <template v-if="view === 'try'">
      <div class="form">
        <label
          >버전<select v-model="selected" @change="result = ''">
            <option v-for="(v, i) in versions" :key="i" :value="i">{{ v.name }} · {{ v.base }}</option>
          </select></label
        >
        <label
          >입력 문장<textarea rows="3" placeholder="데이터셋에 등장하는 단어를 입력하세요." v-model="input" /></label
        ><button class="primary" :disabled="!input.trim()" @click="testInput">키워드 일치 예시 보기</button>
        <div v-if="result" class="sample">{{ result }}</div>
      </div>
    </template>
    <template v-else>
      <div v-if="view === 'compare'" class="cluster">
        <select v-model="show" @change="evaluated = false" aria-label="평가 분할">
          <option value="test">테스트 {{ test.length }}건</option>
          <option value="cv">교차 검증 {{ training.length }}건</option></select
        ><button
          class="btn"
          :disabled="!(show === 'test' ? test.length : training.length)"
          @click="
            () => {
              evaluated = true
              record('모델 비교 · 시뮬레이션')
            }
          "
        >
          평가 시뮬레이션
        </button>
      </div>
      <div class="entry" v-for="v in versions" :key="v.name">
        <GitBranch />
        <div class="grow">
          <b>{{ v.name }}　{{ v.base }}</b
          ><small>{{ v.detail }}</small>
          <details v-if="v.snapshot">
            <summary>실행 조건</summary>
            <pre>{{ JSON.stringify(v.snapshot, null, 2) }}</pre>
          </details>
        </div>
        <div v-if="view !== 'serving'">
          {{ metric }} <b class="purple">{{ (v.value + (evaluated && show === 'cv' ? 1.2 : 0)).toFixed(1) }}%</b>
        </div>
        <button class="btn" v-if="view !== 'compare'" @click="load(v)">
          <Monitor />{{ v.loaded ? '서빙 중단' : '서빙 시작' }}
        </button>
      </div>
      <p v-if="evaluated">예시 평가 완료 · {{ show === 'cv' ? '교차 검증' : '테스트' }} 결과를 표시했습니다.</p>
      <div class="actions">
        <button class="btn" @click="jump('try')">써 보기</button
        ><button class="primary" @click="jump('training')">새 학습</button>
      </div>
    </template>
  </section>
</template>

<style scoped>
.preparation {
  padding: 20px;
  margin-bottom: 18px;
}
.requirements {
  margin-top: 16px;
  gap: 8px 22px;
  font-size: 14px;
  color: var(--mid);
}
.requirements b {
  font-size: 16px;
  font-variant-numeric: tabular-nums;
}
.notice {
  color: #875011;
  margin-top: 12px;
}
</style>
