<!-- 적용 전 미리보기와 각 모듈의 검토 대기열 -->
<script setup>
import { ref, computed, watch, onMounted, onUnmounted } from 'vue'
import { ArrowLeft, ArrowRight, Check, Lock, ChevronRight, Sparkles, Undo2 } from '@lucide/vue'
import { hasQuery, hasNegative, hasDocument, negativesOf, questionPage } from './searchFlow'
import NextReview from './NextReview.vue'
import { searchProposal, negativeFinder, negativeStats } from './helperSearch'
import { demoReply, maskContact } from './helperReview'
import { corrections } from './data'
import {
  route,
  view,
  kind,
  report as r,
  active,
  id,
  go,
  jump,
  update,
  patch,
  clean,
  state,
  plan,
  chatIssue,
  canUndo,
  undo,
  fmt,
} from './store'
// 경로가 바뀌면 상위 화면에서 검토 창도 새로 연다.
const scope = route.value.split('/')[2] || ''
const issueScope = scope.startsWith('issue-')
const matchesIssue = (x) => !issueScope || 'issue-' + encodeURIComponent(chatIssue(x)) === scope
const issueName = issueScope ? active.value.find(matchesIssue) : null
const onlyHeld = scope === 'held'
const onlyConflicts = scope === 'conflicts'
const firstEvent = state.events[0]?.id ?? 0
const recent = computed(() => state.events.find((e) => e.id > firstEvent && e.key === id.value && canUndo(e)))
const autoTitle =
  { duplicates: kind.value === 'search' ? '중복 문서' : '중복 문장', spaces: '공백 정리' }[scope] || '규칙으로 정리'
const auto = computed(() =>
  scope === 'duplicates'
    ? r.value.duplicates
    : scope === 'spaces'
      ? r.value.spaces
      : [...r.value.duplicates, ...r.value.spaces],
)
const checked = ref(auto.value.map((x) => x.id))
const selected = computed(() => auto.value.filter((x) => checked.value.includes(x.id)))
const excluded = computed(() => selected.value.filter((x) => r.value.duplicates.includes(x)).length)
const originals = computed(() => {
  const first = new Map()
  for (const x of active.value) {
    const key = clean(x.text)
    if (!first.has(key)) first.set(key, x.id)
  }
  return first
})
function apply() {
  const spaces = selected.value.length - excluded.value
  const description = [
    autoTitle,
    excluded.value ? '휴지통 이동 ' + excluded.value + '건' : '',
    spaces ? '공백 정리 ' + spaces + '건' : '',
  ]
    .filter(Boolean)
    .join(' · ')
  update(
    description,
    selected.value.map((x) =>
      r.value.duplicates.includes(x) ? { ...x, trash: true } : { ...x, text: clean(x.text), origin: '규칙' },
    ),
  )
  checked.value = []
}
const ready = ref(false)
const batch = ref(3)
const shownIds = ref([])
function openSuggestions() {
  shownIds.value = r.value.ai.slice(0, batch.value).map((x) => x.id)
}
function proposal(x) {
  if (kind.value === 'search') return searchProposal(x)
  if (kind.value === 'classify') return { label: corrections.get(x.text) }
  if (kind.value === 'judge') return { verdict: x.score >= plan.value.cutoff ? '성공' : '실패', source: '점수 채택' }
  const answer = demoReply(x, id.value)
  return answer ? { answer, synthetic: true } : null
}
// 한 건을 결정해도 이번에 열어 보지 않은 제안이 일괄 승인 대상에 섞이지 않는다.
const candidates = computed(() => r.value.ai.filter((x) => shownIds.value.includes(x.id)))
watch(candidates, (items) => {
  if (kind.value === 'judge') for (const x of items) state.exposed[id.value + '-' + x.id] = true
})
const negative = computed(() =>
  active.value
    .filter((x) => hasDocument(x) && hasQuery(x) && !hasNegative(x))
    .sort(
      (a, b) => Number(b.id === Number(route.value.split('/')[2])) - Number(a.id === Number(route.value.split('/')[2])),
    ),
)
const usage = computed(() => negativeStats(active.value))
const negText = computed(() => negativeFinder(active.value))
const approvable = computed(() => candidates.value.filter((x) => proposal(x)))
function accept(items) {
  if (kind.value === 'judge') items.forEach((x) => (state.exposed[id.value + '-' + x.id] = true))
  update(
    '제안 ' + items.length + '건 승인',
    items.map((x) => ({ ...x, ...proposal(x), origin: 'AI 제안 · 예시' })),
  )
}
const deferred = computed(() =>
  active.value.filter((x) => x.decision === '보류' && matchesIssue(x) && (view.value !== 'pairs' || x.rejected)),
)
const queue = computed(() => {
  if (onlyHeld) return deferred.value
  if (onlyConflicts) return []
  if (view.value === 'pairs') return active.value.filter((x) => x.rejected && !x.decision)
  return r.value.review.filter(matchesIssue)
})
const pos = ref(0)
const conflicts = computed(() => (kind.value === 'classify' && (!scope || onlyConflicts) ? r.value.conflicts : []))
const group = computed(() => conflicts.value[pos.value % conflicts.value.length])
const quantity = computed(() => (group.value ? conflicts.value.length : queue.value.length))
const reviewTitle = onlyHeld
  ? '보류한 항목'
  : onlyConflicts
    ? '라벨 충돌'
    : scope === 'short'
      ? '짧은 문장'
      : scope === 'pending'
        ? '미판정 실행'
        : issueScope
          ? issueName
            ? chatIssue(issueName)
            : '선택한 검사'
          : view.value === 'pairs'
            ? '선호 쌍'
            : '직접 검토'
const current = computed(() => queue.value[pos.value % queue.value.length])
const options = computed(() => [...new Set(group.value?.map((x) => x.label) || [])])
function unify(label) {
  const changes = group.value.filter((x) => x.label !== label)
  update(
    changes.map((x) => '#' + x.id).join(', ') + ' → ' + label,
    changes.map((x) => ({ ...x, label, origin: '사람 판정' })),
  )
}
const exposed = computed(() => state.exposed[id.value + '-' + current.value?.id])
function reveal() {
  state.exposed[id.value + '-' + current.value.id] = true
}
function vote(value, adopt = false) {
  const source = adopt ? '점수 채택' : exposed.value ? '점수 참고' : '독립 판정'
  patch(
    current.value,
    { source, verdict: value, decision: '' },
    '#' + current.value.id + ' · ' + source + ' · ' + value,
  )
}
function choose(value) {
  const x = current.value
  const values = { decision: value }
  if (value === '제외') {
    values.trash = true
    delete values.decision
  }
  if (value === '선호 뒤집기') Object.assign(values, { answer: x.rejected, rejected: x.answer, flipped: !x.flipped })
  if (value === '개인정보 가리기') {
    Object.assign(values, { text: maskContact(x.text), answer: maskContact(x.answer) })
  }
  patch(x, values, '#' + x.id + ' · ' + value)
}
function hot(e) {
  if (
    view.value !== 'manual' ||
    document.querySelector('dialog[open]') ||
    e.ctrlKey ||
    e.metaKey ||
    /INPUT|TEXTAREA/.test(e.target.tagName)
  )
    return
  if (group.value && options.value[Number(e.key) - 1]) unify(options.value[Number(e.key) - 1])
  if (e.key === 'ArrowRight' && quantity.value > 1) pos.value++
  if (e.key === 'ArrowLeft' && quantity.value > 1) pos.value += quantity.value - 1
}
onMounted(() => window.addEventListener('keydown', hot))
onUnmounted(() => window.removeEventListener('keydown', hot))
const reason = computed(
  () =>
    ({
      classify: '짧은 문장',
      judge: '실행 판정',
      chat: (current.value && chatIssue(current.value)) || '선호 쌍 확인',
      search: '오답 확인',
    })[kind.value],
)
</script>
<template>
  <div class="line review-context" v-if="['auto', 'manual', 'pairs'].includes(view)">
    <button class="text" @click="jump('overview')"><ArrowLeft />진단으로 돌아가기</button>
    <div v-if="recent" class="cluster" role="status">
      <small>{{ recent.text }}</small>
      <button class="text purple" @click="undo(recent)"><Undo2 />이번 변경 되돌리기</button>
    </div>
  </div>
  <section class="panel box" v-if="view === 'auto' && !auto.length" role="status">
    <h2><Check /> {{ autoTitle }} · 남은 항목 없음</h2>
    <p>현재 데이터 {{ fmt(active.length) }}건</p>
    <NextReview />
  </section>
  <div class="layout autocheck" v-else-if="view === 'auto'">
    <section class="panel">
      <div class="inset">
        <h2>{{ autoTitle }} · 수정 전후 비교</h2>
        <p v-if="scope !== 'spaces' && r.duplicates.length">
          {{ kind === 'search' ? '본문과 질문·답·오답이 같은 문서' : '문장과 라벨이 같은 항목' }} 중 첫 항목을 유지하고
          선택한 여분을 휴지통으로 옮깁니다.
        </p>
        <p v-if="scope !== 'duplicates' && r.spaces.length">
          앞뒤 공백을 지우고 연속된 공백과 탭을 한 칸으로 줄입니다.
        </p>
        <div class="cluster">
          <button class="btn" @click="checked = auto.map((x) => x.id)">전체 선택</button>
          <button class="text" @click="checked = []">선택 해제</button>
        </div>
      </div>
      <label v-for="x in auto" :key="x.id" class="entry checkrow">
        <input type="checkbox" v-model="checked" :value="x.id" />
        <div>
          <small>#{{ x.id }} · {{ x.title || x.label || '원문' }} · {{ x.split }}</small>
          <template v-if="r.duplicates.includes(x)">
            {{ x.text.slice(0, 150) }}{{ x.text.length > 150 ? '…' : '' }}
            <small class="purple">#{{ originals.get(clean(x.text)) }} 유지 · #{{ x.id }} 휴지통 이동</small>
          </template>
          <template v-else>
            <span class="source-text">수정 전　「{{ x.text }}」</span>
            <small class="purple source-text">수정 후　「{{ clean(x.text) }}」</small>
          </template>
        </div>
      </label>
    </section>
    <section class="panel box summary sticky">
      <h2>적용 범위</h2>
      <div class="line" aria-live="polite">
        남은 후보 {{ fmt(auto.length) }}건<b>{{ fmt(selected.length) }}건 선택</b>
      </div>
      <div class="line" v-if="scope !== 'spaces'">
        휴지통 이동<b>{{ fmt(excluded) }}건</b>
      </div>
      <div class="line" v-if="scope !== 'duplicates'">
        공백 정리<b>{{ fmt(selected.length - excluded) }}건</b>
      </div>
      <p>전체 데이터 {{ fmt(active.length) }}건 → {{ fmt(active.length - excluded) }}건</p>
      <button class="primary wide" :disabled="!selected.length" @click="apply">
        선택 {{ selected.length }}건 적용
      </button>
      <button class="text" @click="jump('history')">변경 이력 보기</button>
    </section>
  </div>
  <section class="panel box" v-else-if="['suggestions', 'queries', 'negative'].includes(view)">
    <template v-if="view === 'negative'"
      ><button v-if="!state.settings.embed && negative.length" class="option warn" @click="go('settings')">
        오답 후보를 찾으려면 임베딩 연결 켜기
      </button>
      <h2>헷갈리는 오답 연결하기</h2>
      <p v-if="usage.linked">
        오답 연결 {{ fmt(usage.linked) }}개 · 서로 다른 문서 {{ fmt(usage.distinct) }}개 · 한 문서에 최대
        {{ usage.max }}개 ({{ usage.ratio }}%)
      </p>
      <p class="warn" v-if="usage.warning">
        같은 문서가 전체 오답의 20% 이상입니다. 질문과 관련 있는지 확인하세요. “{{ usage.example.slice(0, 64) }}…”
      </p>
      <p>질문과 관련 있어 보이지만 정답은 아닌 문서를 하드 네거티브라고 해요. 모델이 두 문서를 구별하는 데 쓰입니다.</p>
      <div v-if="!active.length" class="sample">
        질문의 바탕이 될 문서가 필요해요.
        <button class="btn wide" @click="jump('imports')">문서 가져오기<ArrowRight /></button>
      </div>
      <div v-else-if="!active.some(hasQuery)" class="question-first">
        <div>
          <h3>먼저 문서에 질문을 붙여 주세요</h3>
          <p>
            문서 {{ active.length }}건 중 질문이 있는 문서가 없습니다. 질문을 만든 뒤 승인하면 오답을 연결할 수 있어요.
          </p>
          <button class="primary" @click="jump(questionPage)">
            {{ questionPage === 'queries' ? '질문 만들기' : '문서에서 직접 입력' }}<ArrowRight />
          </button>
        </div>
        <div class="mini-example">
          <b>예시</b>
          <dl>
            <dt>질문</dt>
            <dd>한강은 어느 바다로 흐르나요?</dd>
            <dt>정답 문서</dt>
            <dd>한강은 서해로 흐른다.</dd>
            <dt>오답 문서</dt>
            <dd>낙동강은 남해로 흐른다.</dd>
          </dl>
        </div>
      </div>
      <div v-else-if="!negative.length && active.some((x) => hasQuery(x) && !hasDocument(x))" class="sample">
        정답이 없는 질문이 있습니다.<button class="text wide" @click="jump('data/no-answer')">
          정답 입력<ArrowRight />
        </button>
      </div>
      <p v-else-if="!negative.length">질문이 있는 모든 문서에 오답을 연결했습니다.</p>
      <template v-else
        ><p>연결 {{ active.filter(hasNegative).length }}건 · 남은 질문 {{ negative.length }}건</p>
        <div class="sample">
          <small>질문</small>{{ negative[0].query }}<small>정답</small>{{ negative[0].text.slice(0, 180) }}
        </div>
        <div class="cluster">
          <button v-if="!ready" class="primary" :disabled="!state.settings.embed" @click="ready = true">
            오답 후보 찾기 · 시뮬레이션
          </button>
          <button class="btn" @click="go(id + '/data/' + negative[0].id)">직접 입력</button>
        </div>
        <template v-if="ready"
          ><div class="sample">
            <small>다른 문서 · 사람이 적합성을 확인하세요</small
            >{{ negText(negative[0])?.slice(0, 250) || '다른 문서가 없습니다.' }}
          </div>
          <div class="cluster">
            <button
              class="primary"
              :disabled="!negText(negative[0])"
              @click="
                () => {
                  patch(negative[0], { negative: negText(negative[0]), moreNegatives: [], decision: '' }, '오답 연결')
                  ready = false
                }
              "
            >
              오답으로 연결
            </button>
          </div></template
        ></template
      >
      <details v-if="active.some(hasNegative)">
        <summary>연결된 오답 검토</summary>
        <div class="entry" v-for="a in active.filter(hasNegative)" :key="a.id">
          <div class="grow">
            {{ a.query
            }}<small>{{
              negativesOf(a)
                .map((t) => t.slice(0, 100))
                .join(' · ')
            }}</small>
          </div>
          <button class="btn" @click="patch(a, { negative: '', moreNegatives: [], decision: '' }, '오답 연결 해제')">
            {{ negativesOf(a).length > 1 ? '오답 전체 해제' : '연결 해제' }}
          </button>
        </div>
      </details>
    </template>
    <template v-else>
      <div class="line">
        <h2><Sparkles /> {{ kind === 'search' ? '문서에서 질문 만들기' : 'AI 수정 제안' }}</h2>
        <span class="badge">에이전트 제안 · 데모</span>
      </div>
      <p v-if="kind === 'search'">
        질문을 제안할 수 있는 문서 {{ r.ai.length }}건 · 문서 제목으로 예시 질문을 만듭니다. 승인한 질문은 합성 데이터로
        표시합니다.
      </p>
      <p v-else>후보 {{ r.ai.length }}건 · 예시와 규칙으로 제안합니다. 승인하기 전에는 데이터가 바뀌지 않습니다.</p>
      <div v-if="!state.settings.llm || (kind === 'judge' && !state.settings.judge)" class="warn option">
        에이전트가 꺼져 있습니다.<button @click="go('settings')">시스템 설정</button>
      </div>
      <div v-else-if="!r.ai.length" class="empty">남은 제안 후보가 없습니다.<NextReview /></div>
      <template v-else>
        <p v-if="kind === 'judge'">제안을 열면 표시한 실행은 점수 참고 대상으로 기록됩니다.</p>
        <div class="cluster">
          <select v-model.number="batch" aria-label="제안 개수" @change="shownIds = []">
            <option v-for="n in [1, 3, 10, 30]" :key="n" :value="n">최대 {{ n }}건</option>
          </select>
          <button v-if="!candidates.length" class="primary" @click="openSuggestions">
            {{ kind === 'search' ? '질문 제안 보기' : '제안 생성' }}
          </button>
          <button v-else class="btn" @click="shownIds = []">제안 닫기</button>
        </div>
        <template v-if="candidates.length"
          ><div class="sample" v-for="x in candidates" :key="x.id">
            <small>#{{ x.id }} · {{ x.title || x.label || '원문' }}</small
            >{{ x.text.slice(0, 170) }}
            <p v-if="proposal(x)" class="purple">
              제안 → {{ proposal(x).query || proposal(x).label || proposal(x).answer || proposal(x).verdict }}
            </p>
            <p v-else>예시 답변을 만들 근거가 부족합니다. 직접 편집해 주세요.</p>
            <div class="cluster">
              <button class="btn" @click="patch(x, { skipAI: true }, '제안 거절')">거절</button>
              <button class="btn" @click="go(id + '/data/' + x.id)">직접 편집</button>
              <button v-if="proposal(x)" class="primary" @click="accept([x])">이 제안 승인</button>
            </div>
          </div>
          <button class="primary" v-if="approvable.length > 1" @click="accept(approvable)">
            표시된 {{ approvable.length }}건 모두 승인
          </button></template
        >
      </template>
    </template>
  </section>
  <div v-else class="layout">
    <section class="panel box">
      <template v-if="kind === 'classify' && group">
        <div class="line">
          <h2>라벨 충돌 검토</h2>
          <span class="badge amber">{{ r.conflicts.length }}묶음 남음</span>
        </div>
        <div class="sample">
          <small>같은 문장 {{ group.length }}개</small>{{ group[0].text }}
        </div>
        <h3>어느 라벨로 통일할까요?</h3>
        <button class="option" v-for="(label, i) in options" :key="label" @click="unify(label)">
          <kbd>{{ i + 1 }}</kbd>
          <div>
            <b>{{ label }}</b
            ><small>{{ group.map((x) => '#' + x.id + (x.label === label ? ' 유지' : ' 변경')).join(' · ') }}</small>
          </div>
          <ArrowRight />
        </button>
        <p>선택한 라벨이 이 묶음에 즉시 반영됩니다.</p>
      </template>
      <template v-else-if="current">
        <div class="line">
          <h2>{{ reason }}</h2>
          <span class="badge">#{{ current.id }}</span>
        </div>
        <div class="sample">
          <template v-if="current.query"><small>질문</small>{{ current.query }}</template>
          <small>{{ kind === 'judge' ? '고객 요청' : current.title || '원문' }}</small
          >{{ current.text.slice(0, 1200) || '입력 내용 없음' }}
          <template v-if="current.answer"
            ><small>{{ current.rejected ? '선호 응답' : '응답' }}</small
            >{{ current.answer }}</template
          >
          <template v-if="current.rejected"><small>비선호 응답</small>{{ current.rejected }}</template>
        </div>
        <details v-if="current.messages">
          <summary>원본 대화 · 도구 호출 보기</summary>
          <pre>{{ JSON.stringify(current.messages, null, 2) }}</pre>
        </details>
        <template v-if="kind === 'judge'">
          <p>{{ exposed ? '점수 참고 · 독립 검증에서 제외됩니다.' : '독립 검증 · 먼저 답변을 판정하세요.' }}</p>
          <button v-if="!exposed && typeof current.score === 'number'" class="option" @click="reveal">
            <Lock />채점기 점수 보기 · 독립 검증에서 제외<ChevronRight />
          </button>
          <button
            v-if="exposed && typeof current.score === 'number'"
            class="option picked"
            @click="vote(current.score >= plan.cutoff ? '성공' : '실패', true)"
          >
            점수 {{ current.score }} · {{ current.score >= plan.cutoff ? '성공' : '실패' }} 채택
          </button>
          <div class="actions">
            <button v-if="!onlyHeld" class="btn" @click="choose('보류')">보류</button
            ><button class="btn" @click="vote('실패')">실패로 판정</button
            ><button class="primary" @click="vote('성공')">성공으로 판정</button>
          </div>
        </template>
        <template v-else>
          <div class="actions">
            <button class="btn" @click="go(id + '/data/' + current.id)">편집</button>
            <button v-if="!onlyHeld" class="btn" @click="choose('보류')">보류</button
            ><button v-if="kind !== 'search'" class="btn" @click="choose('유지')">유지</button
            ><button class="btn" @click="choose('제외')">제외</button>
            <button v-if="current.rejected" class="primary" @click="choose('선호 뒤집기')">선호 뒤집기</button>
            <button v-if="reason === '개인정보'" class="primary" @click="choose('개인정보 가리기')">
              개인정보 가리기
            </button>
            <button v-if="kind === 'search'" class="primary" @click="go(id + '/negative/' + current.id)">
              오답 연결
            </button>
          </div>
        </template>
      </template>
      <div v-else class="empty" role="status">
        <Check />
        <h2>{{ reviewTitle }} · {{ !onlyConflicts && deferred.length ? '이번 검토 종료' : '남은 항목 없음' }}</h2>
        <p v-if="!onlyConflicts && deferred.length">보류한 {{ deferred.length }}건은 아직 결정하지 않았습니다.</p>
        <NextReview />
      </div>
      <div class="cluster" v-if="quantity > 1">
        <button class="text" @click="pos += quantity - 1"><ArrowLeft />이전 항목</button>
        <small>{{ (pos % quantity) + 1 }} / {{ quantity }}</small>
        <button class="text" @click="pos++">다음 항목<ArrowRight /></button>
      </div>
    </section>
    <section class="panel box summary" aria-live="polite">
      <h2>{{ reviewTitle }} 현황</h2>
      <div v-if="kind === 'classify' && (!scope || onlyConflicts)" class="line">
        라벨 충돌<b>{{ conflicts.length }}묶음 남음</b>
      </div>
      <template v-if="!onlyConflicts">
        <div class="line" v-if="!onlyHeld">
          {{ kind === 'classify' ? '짧은 문장' : '미검토' }}<b>{{ queue.length }}건 남음</b>
        </div>
        <div class="line">
          보류<b>{{ deferred.length }}건</b>
        </div>
        <button v-if="deferred.length && !onlyHeld" class="btn wide" @click="jump('manual/held')">
          전체 보류 목록 보기
        </button>
      </template>
      <button v-if="onlyHeld && current" class="btn wide" @click="patch(current, { decision: '' }, '보류 해제')">
        보류 해제 · 검토 대기열로
      </button>
      <button v-if="kind === 'judge'" class="btn wide" @click="jump('validation')">채점기 검증 결과</button>
      <button class="text" @click="jump('history')">변경 이력 보기<ArrowRight /></button>
    </section>
  </div>
</template>
<style scoped>
.review-context {
  margin-bottom: 12px;
}
.review-context small {
  margin: 0;
}
.source-text {
  white-space: pre-wrap;
}
</style>
